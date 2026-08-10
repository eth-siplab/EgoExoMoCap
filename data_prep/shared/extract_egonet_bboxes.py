# --------------------------------------------
# Compute EgoNet-predicted wearer bboxes.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""For each test seq, run EgoNet, project the predicted SMPL-H joints to the
observer camera, and compute a bbox (rect + square) with 1.25x scale + 50px
padding. Save to dataset/nymeria_extracted/test/<seq>/bbox_egonet.npz.

Output shape: (T,) matching original observer.npz length. Frame 0 is invalid
(EgoNet uses sparse[1:], so frame 0 has no prediction).

Usage:
    python extract_egonet_bboxes.py \
        --opt options/test_nymeria_real_tracker_3pt.yaml
"""
import argparse
import sys
import os
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent          # data_prep/shared
REPO = Path(__file__).resolve().parents[2]       # repo root (holds third_party/, data_loaders/, ...)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO))


def compute_bbox_egonet(uv_K, z_K, W, H, scale=1.25, pad_px=50):
    """uv: (K, 2), z: (K,). Returns (rect_xyxy, sq_xyxy, valid)."""
    inside = (z_K > 0) & (uv_K[:, 0] >= 0) & (uv_K[:, 0] < W) & (uv_K[:, 1] >= 0) & (uv_K[:, 1] < H)
    if int(inside.sum()) < 5:
        return np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), False
    pts = uv_K[inside]
    x0, y0 = pts.min(axis=0); x1, y1 = pts.max(axis=0)
    cx = 0.5 * (x0 + x1); cy = 0.5 * (y0 + y1)
    w_box = (x1 - x0) * scale + 2 * pad_px
    h_box = (y1 - y0) * scale + 2 * pad_px
    rx0 = cx - w_box / 2; rx1 = cx + w_box / 2
    ry0 = cy - h_box / 2; ry1 = cy + h_box / 2
    rect = np.array([rx0, ry0, rx1, ry1], dtype=np.float32)
    rect[0::2] = np.clip(rect[0::2], 0, W - 1)
    rect[1::2] = np.clip(rect[1::2], 0, H - 1)
    side = max(rx1 - rx0, ry1 - ry0)
    sq_x0 = cx - side / 2; sq_x1 = cx + side / 2
    sq_y0 = cy - side / 2; sq_y1 = cy + side / 2
    if side <= W:
        if sq_x0 < 0: sq_x0, sq_x1 = 0, side
        elif sq_x1 > W: sq_x1, sq_x0 = W, W - side
    if side <= H:
        if sq_y0 < 0: sq_y0, sq_y1 = 0, side
        elif sq_y1 > H: sq_y1, sq_y0 = H, H - side
    sq = np.array([sq_x0, sq_y0, sq_x1, sq_y1], dtype=np.float32)
    return rect, sq, True


def project_22_to_pixel(joints_world, obs_K, obs_T_dev_cam, oh_pos, oh_R):
    """joints_world (T, 22, 3) world frame -> (T, 22, 2) observer pixel + (T, 22) z."""
    K = obs_K.astype(np.float64)
    R_dev_cam = obs_T_dev_cam[:3, :3].astype(np.float64)
    t_dev_cam = obs_T_dev_cam[:3, 3].astype(np.float64)
    R_w_cam = np.einsum('tij,jk->tik', oh_R.astype(np.float64), R_dev_cam)
    t_w_cam = np.einsum('tij,j->ti', oh_R.astype(np.float64), t_dev_cam) + oh_pos.astype(np.float64)
    Pw = joints_world.astype(np.float64)
    diff = Pw - t_w_cam[:, None, :]
    Pcam = np.einsum('tji,tkj->tki', R_w_cam, diff)
    z = Pcam[..., 2]
    z_safe = np.clip(z[..., None], 1e-3, None)
    pix = np.einsum('ij,tkj->tki', K, Pcam / z_safe)[..., :2]
    return pix.astype(np.float32), z.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--opt', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--scale', type=float, default=1.25)
    ap.add_argument('--pad_px', type=int, default=50)
    args = ap.parse_args()

    with open(args.opt) as f:
        opt = yaml.safe_load(f)

    device = torch.device(args.device)
    from networks.egonet import AvatarNet as EgoNet
    egonet = EgoNet(**opt['net']['network_arguments']['egonet_arguments']).to(device).eval()
    # EgoNet weights come from the single checkpoint (its `egonet.*` sub-keys).
    pretrained = opt['pretrained_model']
    sd = torch.load(pretrained, map_location='cpu')
    if isinstance(sd, dict) and 'params' in sd:
        sd = sd['params']
    ego_sd = {k[len('egonet.'):]: v for k, v in sd.items() if k.startswith('egonet.')}
    egonet.load_state_dict(ego_sd, strict=True)
    print(f'Loaded EgoNet ({len(ego_sd)} tensors) from {pretrained}')

    from human_body_prior.body_model.body_model import BodyModel
    bm = BodyModel(bm_fname=str(REPO / 'third_party/body_models/smplh/SMPLH_NEUTRAL.npz'),
                   num_betas=10).eval().to(device)
    for p in bm.parameters(): p.requires_grad_(False)
    from utils import utils_transform

    # Discover test seqs
    dataset_opt = opt['datasets']['test']
    dataset_opt['phase'] = 'test'
    sys.path.insert(0, str(ROOT))
    from data_loaders.dataset_nymeria import Nymeria_Dataset
    dataset = Nymeria_Dataset(dataset_opt)

    ws = int(dataset_opt['window_size'])
    W = H = 1408

    n_seqs = len(dataset)
    print(f'Processing {n_seqs} test seqs')
    for si in range(n_seqs):
        sample = dataset[si]
        seq_dir = Path(sample['filename']).parent
        out_path = seq_dir / 'bbox_egonet.npz'
        if out_path.exists():
            print(f'[{si+1}/{n_seqs}] {seq_dir.name}: already done, skip')
            continue

        sparse = sample['sparse'].to(device)
        T = sparse.shape[0]                                 # = T_orig - 1 (sliced [1:])
        betas_full = sample['betas_gt'].to(device)          # (T, 16)
        head_T = sample['head_trans4x4_global'].to(device)  # (T, 4, 4)
        head_world = head_T[:, :3, 3]                        # (T, 3)

        obs = np.load(seq_dir / 'observer.npz')
        obs_K = obs['observer_K'].astype(np.float32)
        obs_T_dev_cam = obs['observer_T_dev_cam'].astype(np.float32)
        obs_head_pos = obs['observer_head_pos'].astype(np.float32)
        obs_head_R = obs['observer_head_R'].astype(np.float32)
        T_orig = obs_head_pos.shape[0]                       # original full length
        # Sparse [1:] aligns with observer [1:T+1]; so T = T_orig - 1
        oh_pos = obs_head_pos[1:T+1]
        oh_R = obs_head_R[1:T+1]

        # Run EgoNet on whole sequence in non-overlapping windows
        n_chunks = T // ws
        n_frames = n_chunks * ws
        if n_frames == 0:
            print(f'[{si+1}/{n_seqs}] {seq_dir.name}: too short (T={T} < ws={ws}), skip')
            continue

        ego_root_list, ego_body_list = [], []
        with torch.no_grad():
            for i in range(n_chunks):
                s, e = i * ws, (i + 1) * ws
                ego_in = {'sparse_input': sparse[s:e].unsqueeze(0)}
                eo = egonet(ego_in)
                ego_root_list.append(eo['root_orient'].squeeze(0))
                ego_body_list.append(eo['pose_body'].squeeze(0))
            ego_root = torch.cat(ego_root_list, dim=0)
            ego_body = torch.cat(ego_body_list, dim=0)
            # 6D -> aa
            aa_root = utils_transform.sixd2aa(ego_root.reshape(-1, 6)).reshape(n_frames, 3)
            aa_body = utils_transform.sixd2aa(ego_body.reshape(-1, 6)).reshape(n_frames, 21 * 3)
            betas_n = betas_full[:n_frames, :10].float()
            joints_local = bm(pose_body=aa_body, root_orient=aa_root, betas=betas_n).Jtr[:, :22, :]
            head_world_n = head_world[:n_frames]
            joints_world = joints_local - joints_local[:, 15:16, :] + head_world_n[:, None, :]
            joints_world_np = joints_world.cpu().numpy()                  # (n_frames, 22, 3)

        # Project + bbox
        oh_pos_n = oh_pos[:n_frames]; oh_R_n = oh_R[:n_frames]
        pix, z = project_22_to_pixel(joints_world_np, obs_K, obs_T_dev_cam, oh_pos_n, oh_R_n)

        # Output arrays full length T_orig: frame 0 + frames n_frames+1..T_orig invalid (0).
        # Active frames are 1..n_frames (inclusive).
        bbox_rect = np.zeros((T_orig, 4), dtype=np.float32)
        bbox_sq = np.zeros((T_orig, 4), dtype=np.float32)
        bbox_valid = np.zeros((T_orig,), dtype=bool)
        for i in range(n_frames):
            r, s_, ok = compute_bbox_egonet(pix[i], z[i], W, H, scale=args.scale, pad_px=args.pad_px)
            if ok:
                bbox_rect[i + 1] = r
                bbox_sq[i + 1] = s_
                bbox_valid[i + 1] = True

        np.savez_compressed(out_path,
            bbox_xyxy=bbox_rect, bbox_xyxy_square=bbox_sq, bbox_valid=bbox_valid)
        print(f'[{si+1}/{n_seqs}] {seq_dir.name}: T={T_orig}, valid={bbox_valid.sum()}, '
              f'mean_w={(bbox_rect[bbox_valid,2]-bbox_rect[bbox_valid,0]).mean():.0f}px, '
              f'mean_h={(bbox_rect[bbox_valid,3]-bbox_rect[bbox_valid,1]).mean():.0f}px')


if __name__ == '__main__':
    main()
