# --------------------------------------------
# EgoHumans pairs: wearer bbox (stage 2).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""extract_egohumans_pairs_stage2_bbox.py

Stage 2a (pure numpy projection) of EgoHumans pair-seq extraction.

For each pair-seq under dataset/egohumans_extracted/*, project wearer's 22
SMPL-H body joints (from wearer_smplh_fk.npz / joints_pos) into the observer's
upright RGB image plane (using observer.npz fields), and write bbox.npz with
the same schema as Nymeria's:

    bbox_xyxy        (T, 4)  float32  - tight bbox padded by +50 px, clipped
    bbox_xyxy_square (T, 4)  float32  - square bbox centered, side = max(w,h)+100
    bbox_valid       (T,)    bool     - True iff >=5 joints with z>0 inside img

Run:
    python \\
        prepare_scripts/extract_egohumans_pairs_stage2_bbox.py [--limit N]
"""
from __future__ import annotations

import argparse
import traceback
from pathlib import Path

from data_prep import config as cfg

import numpy as np


REPO = Path(__file__).resolve().parents[1]
EXTRACTED = cfg.EGOHUMANS_EXTRACTED
PAD_PX = 50  # matches extract_observer_features.py:166
MIN_VALID_JOINTS = 5  # matches Nymeria convention


def project_joints(joints_pos: np.ndarray,
                   K: np.ndarray,
                   T_dev_cam: np.ndarray,
                   head_pos: np.ndarray,
                   head_R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of EgoExoMoCap's _project_joints_to_pixel.

    Returns:
        pix:    (T, 22, 2) float64 pixel coords (may be outside image)
        z_cam:  (T, 22)    float64 depth in camera frame (z>0 means in front)
    """
    K = K.astype(np.float64)
    R_dev_cam = T_dev_cam[:3, :3].astype(np.float64)
    t_dev_cam = T_dev_cam[:3, 3].astype(np.float64)
    R_w_cam = np.einsum('tij,jk->tik', head_R.astype(np.float64), R_dev_cam)             # (T,3,3)
    t_w_cam = np.einsum('tij,j->ti', head_R.astype(np.float64), t_dev_cam) + head_pos.astype(np.float64)  # (T,3)

    P = joints_pos.astype(np.float64)                                                      # (T, 22, 3)
    diff = P - t_w_cam[:, None, :]                                                         # (T, 22, 3)
    P_cam = np.einsum('tji,tkj->tki', R_w_cam, diff)                                       # (T, 22, 3) cam-frame
    z = P_cam[..., 2]                                                                       # (T, 22)
    safe_z = np.where(z > 1e-3, z, 1e-3)
    pix = np.einsum('ij,tkj->tki', K, P_cam / safe_z[..., None])[..., :2]                  # (T, 22, 2)
    return pix, z


def compute_bboxes(pix: np.ndarray, z: np.ndarray, img_size: int) -> dict:
    """Tight + square bbox, plus validity, matching Nymeria's convention.

    Args:
        pix:   (T, 22, 2)
        z:     (T, 22) depth in cam frame; z>0 = in front
        img_size: scalar (img is square)
    """
    T = pix.shape[0]
    in_front = z > 0                                                                       # (T, 22)
    in_img = ((pix[..., 0] >= 0) & (pix[..., 0] < img_size) &
              (pix[..., 1] >= 0) & (pix[..., 1] < img_size))                               # (T, 22)
    visible = in_front & in_img                                                            # (T, 22)
    n_visible = visible.sum(axis=-1)                                                       # (T,)
    valid = n_visible >= MIN_VALID_JOINTS                                                  # (T,)

    bbox_xyxy = np.zeros((T, 4), dtype=np.float32)
    bbox_xyxy_square = np.zeros((T, 4), dtype=np.float32)

    for t in range(T):
        if not valid[t]:
            continue
        pts = pix[t]                                                                       # (22, 2)
        mask = in_front[t]                                                                 # (22,)
        if mask.sum() == 0:
            continue
        sel = pts[mask]
        x0 = float(sel[:, 0].min()); y0 = float(sel[:, 1].min())
        x1 = float(sel[:, 0].max()); y1 = float(sel[:, 1].max())
        # tight bbox padded + clipped to image
        tx0 = max(0.0, x0 - PAD_PX); ty0 = max(0.0, y0 - PAD_PX)
        tx1 = min(img_size - 1.0, x1 + PAD_PX); ty1 = min(img_size - 1.0, y1 + PAD_PX)
        bbox_xyxy[t] = (tx0, ty0, tx1, ty1)

        # square bbox: center same as tight (post-pad), side = max(w, h) (no clipping;
        # caller can clip later if it wants to crop strictly inside image)
        cx = 0.5 * (tx0 + tx1); cy = 0.5 * (ty0 + ty1)
        side = max(tx1 - tx0, ty1 - ty0)
        half = 0.5 * side
        bbox_xyxy_square[t] = (cx - half, cy - half, cx + half, cy + half)

    return {
        'bbox_xyxy': bbox_xyxy,
        'bbox_xyxy_square': bbox_xyxy_square,
        'bbox_valid': valid,
    }


def process_pair(pair_dir: Path) -> str:
    fk = np.load(pair_dir / 'wearer_smplh_fk.npz')
    obs = np.load(pair_dir / 'observer.npz')
    joints_pos = fk['joints_pos']                                                          # (T, 22, 3)
    img_size = int(obs['observer_img_size'][0])                                            # 1408
    pix, z = project_joints(joints_pos, obs['observer_K'],
                             obs['observer_T_dev_cam'],
                             obs['observer_head_pos'], obs['observer_head_R'])
    bboxes = compute_bboxes(pix, z, img_size)

    tmp = pair_dir / 'bbox.npz.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **bboxes)
    tmp.replace(pair_dir / 'bbox.npz')

    n_valid = int(bboxes['bbox_valid'].sum())
    T = pix.shape[0]
    return f'{n_valid}/{T} valid'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--skip-existing', action='store_true')
    args = ap.parse_args()

    pair_dirs = sorted(d for d in EXTRACTED.iterdir() if d.is_dir())
    if args.limit:
        pair_dirs = pair_dirs[:args.limit]
    print(f'[stage2-bbox] {len(pair_dirs)} pair-seqs')

    n_ok = 0; n_skip = 0; n_fail = 0
    for i, pd in enumerate(pair_dirs):
        if args.skip_existing and (pd / 'bbox.npz').exists():
            n_skip += 1
            continue
        try:
            msg = process_pair(pd)
            n_ok += 1
            if (i+1) % 100 == 0 or i == 0:
                print(f'  [{i+1}/{len(pair_dirs)}] {pd.name}: {msg}')
        except Exception as e:
            print(f'  [{i+1}/{len(pair_dirs)}] {pd.name} FAIL: {e}')
            traceback.print_exc()
            n_fail += 1
    print(f'\nstage2-bbox: ok={n_ok} skip={n_skip} fail={n_fail}')


if __name__ == '__main__':
    main()
