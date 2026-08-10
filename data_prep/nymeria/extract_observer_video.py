# --------------------------------------------
# Nymeria: observer video + head/wrist + bbox.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Phase A (CPU only): per-seq pipeline that produces

  dataset/nymeria_extracted/<seq>/
    observer_full.mp4       (upright 1408x1408 H.264 CRF=18)
    observer_thumb.mp4      (256x256 thumbnail)
    wearer_ego.npz          head + L/R wrist pos+R (T frames)
    observer.npz            observer head pos+R, K, T_dev_cam
    bbox.npz                bbox_xyxy (T,4) tight rect, bbox_xyxy_square (T,4), bbox_valid (T,)

Phase B (`extract_features_from_video.py`) reads these to run ViTPose+DINO on GPU.

Decoupling CPU and GPU lets Phase A scale to 32+ CPU workers and Phase B to
4 GPU × 4 workers — total runtime ~3 + 1 = 4 hours instead of ~20 hours.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

from data_prep import config as cfg

import numpy as np
import smplx
import torch
from loguru import logger
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

import projectaria_tools.core.calibration as cal
from projectaria_tools.core.sensor_data import TimeDomain
from nymeria.recording_data_provider import create_recording_data_provider

ROOT = Path(__file__).resolve().parents[1]
NYMERIA_ROOT = cfg.NYMERIA_RAW
SMPL_DIR = ROOT / 'third_party' / 'body_models'
SPLIT = os.environ.get('NYMERIA_SPLIT', 'test')  # set NYMERIA_SPLIT=train before launch
OUT_ROOT = cfg.NYMERIA_EXTRACTED / SPLIT
SPLIT_JSON = cfg.SPLIT_JSON

PINHOLE_FOCAL = 704.0
PINHOLE_W = PINHOLE_H = 1408
THUMB_SIZE = 256
N_BODY_JOINTS = 22
BBOX_MIN_VISIBLE = 5
BBOX_PAD_PX = 50


def _apply_runtime_limits(n_threads: int = 4) -> None:
    n = str(max(1, int(n_threads)))
    os.environ['OMP_NUM_THREADS'] = n
    os.environ['MKL_NUM_THREADS'] = n
    os.environ['OPENBLAS_NUM_THREADS'] = n
    os.environ['VECLIB_MAXIMUM_THREADS'] = n
    os.environ['NUMEXPR_NUM_THREADS'] = n
    os.environ['OMP_THREAD_LIMIT'] = n
    try:
        torch.set_num_threads(int(n))
        if hasattr(torch, 'set_num_interop_threads'):
            torch.set_num_interop_threads(int(n))
    except Exception:
        pass


def atomic_write(path: Path, write_fn) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        write_fn(f)
    tmp.replace(path)


def K_upright_from_pinhole(focal: float, W: int, H: int) -> np.ndarray:
    cx = (W - 1) / 2; cy = (H - 1) / 2
    return np.array(
        [[0.0, -focal, H - 1 - cy],
         [focal, 0.0, cx],
         [0.0, 0.0, 1.0]], dtype=np.float32,
    )


def build_remap_grid(pinhole_calib, fisheye_calib, device: torch.device) -> torch.Tensor:
    """Compute grid_sample input grid mapping pinhole(u,v) -> fisheye(u,v).

    Output: float32 tensor (1, H_p, W_p, 2) on `device` with normalized coords
    (x, y) in [-1, 1] for `F.grid_sample(..., align_corners=True)`.
    Computation is one-shot: vectorized pinhole unproject, Python-loop fisheye
    project (~22s for 1408x1408), then GPU upload.
    """
    W_p, H_p = pinhole_calib.get_image_size()
    W_f, H_f = fisheye_calib.get_image_size()
    fx, fy = pinhole_calib.get_focal_lengths()
    cx, cy = pinhole_calib.get_principal_point()
    yy, xx = np.meshgrid(
        np.arange(H_p, dtype=np.float64),
        np.arange(W_p, dtype=np.float64),
        indexing='ij',
    )
    rx = (xx - cx) / fx
    ry = (yy - cy) / fy
    rays = np.stack([rx, ry, np.ones_like(xx)], axis=-1).reshape(-1, 3)

    fish_uv = np.empty((rays.shape[0], 2), dtype=np.float64)
    invalid = np.full(rays.shape[0], False)
    for i, r in enumerate(rays):
        p = fisheye_calib.project_no_checks(r)
        if p is None:
            invalid[i] = True
        else:
            fish_uv[i] = p
    fish_uv[invalid] = -1e6

    grid_x = (fish_uv[:, 0] / (W_f - 1)) * 2 - 1
    grid_y = (fish_uv[:, 1] / (H_f - 1)) * 2 - 1
    grid = np.stack([grid_x, grid_y], axis=-1).reshape(1, H_p, W_p, 2).astype(np.float32)
    return torch.from_numpy(grid).to(device, non_blocking=True)


@torch.inference_mode()
def gpu_remap(fisheye_uint8: np.ndarray, grid: torch.Tensor) -> np.ndarray:
    """fisheye_uint8: (H_f, W_f, 3) uint8. Returns (H_p, W_p, 3) uint8."""
    device = grid.device
    img = torch.from_numpy(fisheye_uint8).to(device, non_blocking=True)
    img = img.permute(2, 0, 1).unsqueeze(0).float()  # (1, 3, H, W)
    out = torch.nn.functional.grid_sample(
        img, grid, mode='bilinear', padding_mode='zeros', align_corners=True,
    )
    out = out.squeeze(0).permute(1, 2, 0).clamp(0, 255).round().to(torch.uint8)
    return out.cpu().numpy()


def get_device_pose(rdp, t_ns):
    if not rdp.has_pose:
        return None
    pose, _ = rdp.get_pose(t_ns, TimeDomain.TIME_CODE)
    Twd = pose.transform_world_device.to_matrix()
    return Twd[:3, 3].astype(np.float32), Twd[:3, :3].astype(np.float32)


def project_joints(joints_world, T_world_camera, K):
    T_cw = np.linalg.inv(T_world_camera)
    R, t = T_cw[:3, :3], T_cw[:3, 3]
    p_cam = joints_world @ R.T + t
    z = p_cam[:, 2]
    p_norm = p_cam / np.maximum(z[:, None], 1e-6); p_norm[:, 2] = 1.0
    uv = (p_norm @ K.T)[:, :2]
    return uv, z


def compute_bbox(uv, z, W, H):
    inside = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W)
              & (uv[:, 1] >= 0) & (uv[:, 1] < H))
    if int(inside.sum()) < BBOX_MIN_VISIBLE:
        return np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), False
    pts = uv[inside]
    x0, y0 = pts.min(axis=0); x1, y1 = pts.max(axis=0)
    rect = np.array([x0 - BBOX_PAD_PX, y0 - BBOX_PAD_PX,
                     x1 + BBOX_PAD_PX, y1 + BBOX_PAD_PX], dtype=np.float32)
    rect[0::2] = np.clip(rect[0::2], 0, W - 1)
    rect[1::2] = np.clip(rect[1::2], 0, H - 1)
    cx = 0.5 * (x0 + x1); cy = 0.5 * (y0 + y1)
    half = 0.5 * max(x1 - x0, y1 - y0) + BBOX_PAD_PX
    side = 2 * half
    if side <= W:
        cx = max(half, min(cx, W - half))
    if side <= H:
        cy = max(half, min(cy, H - half))
    square = np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)
    return rect, square, True


def smpl_joints_world(smplh_npz, T_max=None):
    d = np.load(smplh_npz)
    body_pose_full = d['body_pose']; trans = d['trans']; betas = d['betas']
    T = body_pose_full.shape[0] if T_max is None else min(T_max, body_pose_full.shape[0])
    model = smplx.create(str(SMPL_DIR), model_type='smplh', gender='neutral',
                         use_pca=False, num_betas=10, ext='npz')
    global_orient = body_pose_full[:T, :3]
    body_pose = body_pose_full[:T, 3:66]
    joints = np.zeros((T, N_BODY_JOINTS, 3), dtype=np.float32)
    bs = 256
    zero_hand = torch.zeros((bs, 45), dtype=torch.float32)
    for i in range(0, T, bs):
        n = min(bs, T - i)
        with torch.no_grad():
            out = model(
                betas=torch.from_numpy(betas).float()[None].expand(n, -1),
                global_orient=torch.from_numpy(global_orient[i:i+n]).float(),
                body_pose=torch.from_numpy(body_pose[i:i+n]).float(),
                left_hand_pose=zero_hand[:n],
                right_hand_pose=zero_hand[:n],
                transl=torch.from_numpy(trans[i:i+n]).float(),
            )
        joints[i:i+n] = out.joints[:, :N_BODY_JOINTS].numpy()
    return joints


def extract_one(seq_name: str, force: bool = False, max_frames: int | None = None,
                gpu_id: int = 0) -> bool:
    out_dir = OUT_ROOT / seq_name
    smplh_npz = out_dir / 'smplh.npz'
    np_smplh_npz = out_dir / 'smplh_nymeriaplus.npz'
    csv_path = out_dir / 'timestamps.csv'
    # Use user XSens fit by default, fall back to NymeriaPlus SMPL for NP-only seqs.
    use_np_smplh = (not smplh_npz.exists()) and np_smplh_npz.exists()
    if use_np_smplh:
        smplh_npz = np_smplh_npz
    if not smplh_npz.exists() or not csv_path.exists():
        logger.error(f'{seq_name}: Stage 1 outputs missing')
        return False

    targets = {
        'wearer_ego':   out_dir / 'wearer_ego.npz',
        'observer':     out_dir / 'observer.npz',
        'bbox':         out_dir / 'bbox.npz',
        'thumb':        out_dir / 'observer_thumb.mp4',
        'full':         out_dir / 'observer_full.mp4',
    }
    if all(p.exists() for p in targets.values()) and not force:
        logger.info(f'{seq_name}: Phase A outputs present, skipping')
        return True

    t0 = time.time()
    seq_dir = NYMERIA_ROOT / seq_name

    head_rdp = create_recording_data_provider(seq_dir / 'recording_head')
    obs_rdp = create_recording_data_provider(seq_dir / 'recording_observer')
    lw_rdp = create_recording_data_provider(seq_dir / 'recording_lwrist')
    rw_rdp = create_recording_data_provider(seq_dir / 'recording_rwrist')
    if head_rdp is None or obs_rdp is None:
        logger.error(f'{seq_name}: head/observer recording missing')
        return False

    obs_dev_calib = obs_rdp.vrs_dp.get_device_calibration()
    obs_rgb_calib = obs_dev_calib.get_camera_calib('camera-rgb')
    pinhole_calib = cal.get_linear_camera_calibration(
        image_width=PINHOLE_W, image_height=PINHOLE_H,
        focal_length=PINHOLE_FOCAL, label='camera-rgb-pinhole')
    K_up = K_upright_from_pinhole(PINHOLE_FOCAL, PINHOLE_W, PINHOLE_H)
    T_dev_cam = obs_rgb_calib.get_transform_device_camera().to_matrix().astype(np.float32)

    device = torch.device(f'cuda:{gpu_id}')
    t_lut = time.time()
    remap_grid = build_remap_grid(pinhole_calib, obs_rgb_calib, device)
    logger.info(f'{seq_name}: LUT built in {time.time()-t_lut:.1f}s on cuda:{gpu_id}')

    import pandas as pd
    ts_df = pd.read_csv(csv_path)
    grid_ts_ns = ts_df['t_ns'].to_numpy(dtype=np.int64)
    if max_frames is not None and max_frames < len(grid_ts_ns):
        grid_ts_ns = grid_ts_ns[:max_frames]
    T = len(grid_ts_ns)

    joints_world = smpl_joints_world(smplh_npz)[:T]
    logger.info(f'{seq_name}: SMPL FK done ({T} frames)')

    wh_pos = np.zeros((T, 3), dtype=np.float32); wh_R = np.zeros((T, 3, 3), dtype=np.float32)
    lw_pos = np.zeros((T, 3), dtype=np.float32); lw_R = np.zeros((T, 3, 3), dtype=np.float32)
    rw_pos = np.zeros((T, 3), dtype=np.float32); rw_R = np.zeros((T, 3, 3), dtype=np.float32)
    obs_pos = np.zeros((T, 3), dtype=np.float32); obs_R = np.zeros((T, 3, 3), dtype=np.float32)
    bbox_xyxy = np.zeros((T, 4), dtype=np.float32)
    bbox_xyxy_square = np.zeros((T, 4), dtype=np.float32)
    bbox_valid = np.zeros(T, dtype=bool)

    import imageio.v2 as imageio
    full_tmp = targets['full'].with_name(targets['full'].stem + '.tmp.mp4')
    thumb_tmp = targets['thumb'].with_name(targets['thumb'].stem + '.tmp.mp4')
    full_writer = imageio.get_writer(str(full_tmp), fps=30, codec='libx264',
                                     pixelformat='yuv420p',
                                     ffmpeg_params=['-crf', '18', '-preset', 'fast'])
    thumb_writer = imageio.get_writer(str(thumb_tmp), fps=30, codec='libx264',
                                      pixelformat='yuv420p',
                                      ffmpeg_params=['-crf', '23', '-preset', 'ultrafast'])

    log_every = 1000
    for i, t_ns in enumerate(grid_ts_ns):
        t_ns = int(t_ns)
        for rdp, dst_pos, dst_R in [
            (head_rdp, wh_pos, wh_R),
            (lw_rdp, lw_pos, lw_R),
            (rw_rdp, rw_pos, rw_R),
        ]:
            if rdp is None: continue
            res = get_device_pose(rdp, t_ns)
            if res is None: continue
            dst_pos[i], dst_R[i] = res

        res = get_device_pose(obs_rdp, t_ns)
        blank = np.zeros((PINHOLE_H, PINHOLE_W, 3), dtype=np.uint8)
        if res is None:
            full_writer.append_data(blank)
            thumb_writer.append_data(np.zeros((THUMB_SIZE, THUMB_SIZE, 3), dtype=np.uint8))
            continue
        obs_pos[i], obs_R[i] = res

        T_wd = np.eye(4, dtype=np.float32)
        T_wd[:3, :3] = obs_R[i]; T_wd[:3, 3] = obs_pos[i]
        T_wc = T_wd @ T_dev_cam
        uv, z = project_joints(joints_world[i], T_wc, K_up)
        rect, sq, valid = compute_bbox(uv, z, PINHOLE_W, PINHOLE_H)
        bbox_xyxy[i] = rect
        bbox_xyxy_square[i] = sq
        bbox_valid[i] = valid

        try:
            img_data, _, _ = obs_rdp.get_rgb_image(t_ns, time_domain=TimeDomain.TIME_CODE)
            fisheye = img_data.to_numpy_array()
            pinhole_sw = gpu_remap(fisheye, remap_grid)
            pinhole_up = np.rot90(pinhole_sw, k=-1).copy()
        except Exception as e:
            logger.warning(f'{seq_name}: frame {i} read failed: {e}')
            full_writer.append_data(blank)
            thumb_writer.append_data(np.zeros((THUMB_SIZE, THUMB_SIZE, 3), dtype=np.uint8))
            bbox_valid[i] = False
            continue

        full_writer.append_data(pinhole_up)
        thumb = np.array(Image.fromarray(pinhole_up).resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR))
        thumb_writer.append_data(thumb)

        if (i + 1) % log_every == 0:
            elapsed = time.time() - t0
            logger.info(f'{seq_name}: {i+1}/{T} ({(i+1)/elapsed:.1f} fps)')

    full_writer.close(); thumb_writer.close()

    def _w_wearer(f): np.savez_compressed(f,
        wearer_head_pos=wh_pos, wearer_head_R=wh_R,
        wearer_lwrist_pos=lw_pos, wearer_lwrist_R=lw_R,
        wearer_rwrist_pos=rw_pos, wearer_rwrist_R=rw_R)
    def _w_obs(f): np.savez_compressed(f,
        observer_head_pos=obs_pos, observer_head_R=obs_R,
        observer_K=K_up, observer_T_dev_cam=T_dev_cam,
        observer_img_size=np.array([PINHOLE_W, PINHOLE_H], dtype=np.int32))
    def _w_bbox(f): np.savez_compressed(f,
        bbox_xyxy=bbox_xyxy, bbox_xyxy_square=bbox_xyxy_square, bbox_valid=bbox_valid)

    atomic_write(targets['wearer_ego'], _w_wearer)
    atomic_write(targets['observer'], _w_obs)
    atomic_write(targets['bbox'], _w_bbox)
    full_tmp.replace(targets['full'])
    thumb_tmp.replace(targets['thumb'])

    logger.info(f'{seq_name}: Phase A done ({T} frames, {bbox_valid.sum()} valid) in {time.time()-t0:.1f}s')
    return True


def _worker(seq_chunk, gpu_id, force, max_frames, cpu_threads):
    _apply_runtime_limits(cpu_threads)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    for s in seq_chunk:
        try:
            extract_one(s, force=force, max_frames=max_frames, gpu_id=0)
        except Exception as e:
            logger.error(f'{s}[gpu{gpu_id}] FAILED: {e}')
            traceback.print_exc()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--seqs', nargs='+')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--gpus', nargs='+', type=int, default=[0, 1, 2, 3])
    p.add_argument('--cpu_threads_per_worker', type=int, default=4)
    p.add_argument('--force', action='store_true')
    p.add_argument('--max_frames', type=int, default=None)
    args = p.parse_args()

    if args.seqs:
        seqs = args.seqs
    else:
        with open(SPLIT_JSON) as f:
            seqs = json.load(f)[SPLIT]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.workers <= 1:
        _apply_runtime_limits(args.cpu_threads_per_worker)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpus[0])
        for s in seqs:
            try:
                extract_one(s, force=args.force, max_frames=args.max_frames, gpu_id=0)
            except Exception as e:
                logger.error(f'{s} FAILED: {e}')
                traceback.print_exc()
        return

    chunks = [[] for _ in range(args.workers)]
    for i, s in enumerate(seqs):
        chunks[i % args.workers].append(s)

    ctx = get_context('spawn')
    procs = []
    for w_idx, chunk in enumerate(chunks):
        if not chunk: continue
        gpu_id = args.gpus[w_idx % len(args.gpus)]
        proc = ctx.Process(target=_worker, args=(chunk, gpu_id, args.force,
                                                  args.max_frames,
                                                  args.cpu_threads_per_worker))
        proc.start()
        procs.append(proc)
    for proc in procs:
        proc.join()


if __name__ == '__main__':
    main()
