# --------------------------------------------
# EgoHumans pairs: undistorted observer video (stage 2).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""extract_egohumans_pairs_stage2_video.py

Stage 2b: produce upright pinhole videos (observer_full.mp4 + observer_thumb.mp4)
for each pair-seq.

Strategy: a video is uniquely determined by (scene, subseq, observer_aria), so we
encode ONE canonical video per such tuple into a cache dir, then symlink it from
each pair-seq's directory. This avoids ~12x redundant encoding.

Per-aria undistort map (per-subseq intrinsics, cached as .npz next to the calib
dir, mirroring EgoHumans' own convention) is built once via the radtanthinprsim
projection model (vectorised). Then cv2.remap turns each frame into a sideways
pinhole; cv2.rotate(ROTATE_90_CLOCKWISE) makes it upright.

Output K (saved in stage 1 observer.npz) is the rotated form:
    K_upright = [[0,-f,cy],[f,0,cx],[0,0,1]], f=704, cx=cy=703.5

Run:
    python \\
        prepare_scripts/extract_egohumans_pairs_stage2_video.py \\
        [--limit N] [--workers 4] [--thumb-size 256]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from data_prep import config as cfg

import cv2
import numpy as np


REPO = Path(__file__).resolve().parents[1]
EH_ROOT = cfg.EGOHUMANS_ROOT
EXTRACTED = cfg.EGOHUMANS_EXTRACTED
VIDEO_CACHE = REPO / 'dataset' / 'egohumans_video_cache'

IMG_SIZE = 1408
F_PINHOLE = 704.0
CX_PINHOLE = (IMG_SIZE - 1) / 2.0  # 703.5
FPS = 20


# ----------------------------------------------------------------------
# radtanthinprsim camera model — vectorised image_from_cam.
# Mirrors egohumans/lib/datasets/aria_camera.py: image_from_cam, but operates on
# (N, 3) arrays instead of one point at a time.
# ----------------------------------------------------------------------

def image_from_cam_vec(points_3d: np.ndarray, intr: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Project (N, 3) 3D camera-frame points to (N, 2) Aria fisheye pixel coords.

    intr layout (15,): [f, cx, cy, k0..k5, p0, p1, s0..s3]
    """
    f = intr[0]
    cx = intr[1]; cy = intr[2]
    k = intr[3:9]              # k0..k5  (6 radial coeffs)
    p = intr[9:11]             # p0, p1  (tangential)
    s = intr[11:15]            # s0..s3  (thin prism)

    X = points_3d[:, 0]
    Y = points_3d[:, 1]
    Z = points_3d[:, 2]
    inv_z = 1.0 / np.where(np.abs(Z) > eps, Z, eps)

    u = X * inv_z
    v = Y * inv_z

    r2 = u * u + v * v
    r = np.sqrt(r2)
    th = np.arctan(r)            # theta in radians

    # Radial distortion: th_radial = 1 + sum_{i=0..5} k_i * theta^{2(i+1)}
    th2 = th * th
    th_radial = np.ones_like(r)
    th_pow = th2.copy()
    for i in range(6):
        th_radial = th_radial + th_pow * k[i]
        th_pow = th_pow * th2

    th_divr = np.where(r < eps, np.ones_like(r), th / np.where(r < eps, np.ones_like(r), r))
    scale = th_radial * th_divr  # (N,)
    xr = scale * u
    yr = scale * v

    xr2_plus_yr2 = xr * xr + yr * yr

    # Tangential distortion (mirror egohumans impl):
    # uvDistorted = xr_yr
    # temp = 2 * xr_yr * p
    # uvDistorted += temp * xr_yr + r2 * p     (where r2 = xr^2+yr^2)
    temp_x = 2.0 * xr * p[0]
    temp_y = 2.0 * yr * p[1]
    ud_x = xr + temp_x * xr + xr2_plus_yr2 * p[0]
    ud_y = yr + temp_y * yr + xr2_plus_yr2 * p[1]

    # Thin-prism distortion: add (s0*r2 + s1*r4) to x, (s2*r2 + s3*r4) to y
    r4 = xr2_plus_yr2 * xr2_plus_yr2
    ud_x = ud_x + s[0] * xr2_plus_yr2 + s[1] * r4
    ud_y = ud_y + s[2] * xr2_plus_yr2 + s[3] * r4

    px = f * ud_x + cx
    py = f * ud_y + cy

    # Mark points behind camera with NaN so cv2.remap doesn't sample anything sensible
    behind = Z <= 0
    px = np.where(behind, np.nan, px)
    py = np.where(behind, np.nan, py)
    return np.stack([px, py], axis=-1)


def build_undistort_map(intr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel sideways pinhole (W=H=1408, f=704) -> fisheye pixel coords.
    Returns x_map, y_map both float32 of shape (1408, 1408)."""
    K_pinhole_inv = np.array([
        [1.0 / F_PINHOLE, 0.0, -CX_PINHOLE / F_PINHOLE],
        [0.0, 1.0 / F_PINHOLE, -CX_PINHOLE / F_PINHOLE],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    xs, ys = np.meshgrid(np.arange(IMG_SIZE), np.arange(IMG_SIZE))
    pixels_h = np.stack([xs.ravel(), ys.ravel(), np.ones(IMG_SIZE * IMG_SIZE)], axis=-1)  # (N, 3)
    rays = pixels_h @ K_pinhole_inv.T          # (N, 3) on z=1 plane
    fisheye_pix = image_from_cam_vec(rays, intr)  # (N, 2)
    x_map = fisheye_pix[:, 0].reshape(IMG_SIZE, IMG_SIZE).astype(np.float32)
    y_map = fisheye_pix[:, 1].reshape(IMG_SIZE, IMG_SIZE).astype(np.float32)
    # cv2.remap treats NaN sources as 0; let's replace NaN with a sentinel that's outside the image
    x_map = np.where(np.isnan(x_map), -1.0, x_map)
    y_map = np.where(np.isnan(y_map), -1.0, y_map)
    return x_map, y_map


def parse_first_calib(calib_dir: Path) -> np.ndarray:
    """Read intrinsics(15,) from the FIRST calib .txt in dir. RGB camera (line 2,
    index 1 after header)."""
    first = sorted([p for p in calib_dir.glob('*.txt') if not p.name.startswith('._')],
                   key=lambda p: int(p.stem))[0]
    with open(first) as f:
        lines = [ln.strip() for ln in f.readlines()][1:]
    return np.asarray([float(x) for x in lines[1].split()], dtype=np.float64)


def get_or_build_map(scene: str, subseq: str, aria: str) -> tuple[np.ndarray, np.ndarray]:
    """Cache undistort map at EH_ROOT/<scene>/<subseq>/ego/<aria>/undistort_map_pinhole.npz."""
    cdir = EH_ROOT / scene / subseq / 'ego' / aria / 'calib'
    cache = EH_ROOT / scene / subseq / 'ego' / aria / 'undistort_map_pinhole.npz'
    if cache.exists():
        d = np.load(cache)
        return d['x_map'], d['y_map']
    intr = parse_first_calib(cdir)
    x_map, y_map = build_undistort_map(intr)
    try:
        with open(cache.with_suffix('.npz.tmp'), 'wb') as f:
            np.savez(f, x_map=x_map, y_map=y_map)
        cache.with_suffix('.npz.tmp').replace(cache)
    except Exception:
        pass  # ok if we can't cache
    return x_map, y_map


def encode_one_video(scene: str, subseq: str, aria: str,
                     out_full: Path, out_thumb: Path, thumb_size: int,
                     overwrite: bool = False) -> str:
    if (not overwrite) and out_full.exists() and out_thumb.exists():
        return 'cached'
    img_dir = EH_ROOT / scene / subseq / 'ego' / aria / 'images' / 'rgb'
    # Filter out macOS resource-fork stubs ('._XXXXX.jpg') that pollute int(p.stem)
    img_files = sorted([p for p in img_dir.glob('*.jpg') if not p.name.startswith('._')],
                       key=lambda p: int(p.stem))
    if not img_files:
        raise RuntimeError(f'no jpg in {img_dir}')

    x_map, y_map = get_or_build_map(scene, subseq, aria)

    out_full.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # widely-supported, no ffmpeg dep
    # cv2 picks container by extension, so use .tmp.mp4 then rename to .mp4
    tmp_full = out_full.parent / (out_full.stem + '.tmp.mp4')
    tmp_thumb = out_thumb.parent / (out_thumb.stem + '.tmp.mp4')
    vw_full = cv2.VideoWriter(str(tmp_full), fourcc, FPS, (IMG_SIZE, IMG_SIZE))
    vw_thumb = cv2.VideoWriter(str(tmp_thumb), fourcc, FPS, (thumb_size, thumb_size))
    if not vw_full.isOpened() or not vw_thumb.isOpened():
        raise RuntimeError(f'VideoWriter failed for {out_full}')

    for f in img_files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f'imread failed for {f}')
        # Aria native fisheye is sideways. We remap to a sideways pinhole and
        # then rotate the result 90 CW to upright (matches Nymeria's upright
        # convention and our K_upright in stage1).
        # EgoHumans raw JPG is ALREADY upright (verified vs Aria gen1 + EgoHumans
        # post-processing convention). My undistort_map is built for "upright in,
        # upright out" so the remap output is also upright. No further rotation.
        upright = cv2.remap(img, x_map, y_map, cv2.INTER_CUBIC)
        vw_full.write(upright)
        thumb = cv2.resize(upright, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
        vw_thumb.write(thumb)
    vw_full.release()
    vw_thumb.release()
    tmp_full.replace(out_full)
    tmp_thumb.replace(out_thumb)
    return f'{len(img_files)}f'


def symlink_to(target: Path, link_path: Path) -> None:
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    rel = os.path.relpath(target, link_path.parent)
    link_path.symlink_to(rel)


def process_group(scene: str, subseq: str, aria: str,
                  pair_dirs: list[Path], thumb_size: int,
                  overwrite: bool) -> str:
    cache_dir = VIDEO_CACHE / f'{scene}_{subseq}__o{aria}'
    cache_dir.mkdir(parents=True, exist_ok=True)
    full = cache_dir / 'observer_full.mp4'
    thumb = cache_dir / 'observer_thumb.mp4'
    msg = encode_one_video(scene, subseq, aria, full, thumb, thumb_size, overwrite=overwrite)
    for pd in pair_dirs:
        symlink_to(full,  pd / 'observer_full.mp4')
        symlink_to(thumb, pd / 'observer_thumb.mp4')
    return msg


def parse_pair_meta(pair_dir: Path) -> tuple[str, str, str, str] | None:
    """Return (scene, subseq, wearer, observer) by reading meta.json."""
    try:
        m = json.load(open(pair_dir / 'meta.json'))
        return m['source_scene'], m['source_subseq'], m['wearer_aria'], m['observer_aria']
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None,
                    help='process only first N pair-seqs (debug)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--thumb-size', type=int, default=256)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    pair_dirs = sorted(d for d in EXTRACTED.iterdir() if d.is_dir())
    if args.limit:
        pair_dirs = pair_dirs[:args.limit]

    # Group by (scene, subseq, observer_aria)
    groups: dict[tuple[str, str, str], list[Path]] = {}
    for pd in pair_dirs:
        m = parse_pair_meta(pd)
        if m is None:
            continue
        scene, subseq, _wearer, observer = m
        groups.setdefault((scene, subseq, observer), []).append(pd)

    print(f'[stage2-video] {len(pair_dirs)} pair-seqs -> {len(groups)} unique videos to encode')

    t0 = time.time()
    n_ok = 0; n_fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for (scene, subseq, observer), pds in groups.items():
            f = ex.submit(process_group, scene, subseq, observer, pds,
                          args.thumb_size, args.overwrite)
            futs[f] = (scene, subseq, observer, len(pds))
        for i, f in enumerate(as_completed(futs)):
            scene, subseq, observer, npairs = futs[f]
            try:
                msg = f.result()
                n_ok += 1
                if (i+1) % 20 == 0 or i == 0:
                    elapsed = time.time() - t0
                    rate = (i+1) / elapsed
                    eta = (len(groups) - (i+1)) / max(rate, 1e-9)
                    print(f'  [{i+1}/{len(groups)}] {scene}/{subseq}/{observer} '
                          f'({npairs} pairs) {msg} | rate={rate:.2f}/s eta={eta/60:.1f}m')
            except Exception as e:
                n_fail += 1
                print(f'  [{i+1}/{len(groups)}] {scene}/{subseq}/{observer} FAIL: {e}')
                traceback.print_exc()
    elapsed = time.time() - t0
    print(f'\nstage2-video: ok={n_ok} fail={n_fail}  ({elapsed/60:.1f} min)')


if __name__ == '__main__':
    main()
