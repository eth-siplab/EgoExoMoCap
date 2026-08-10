# --------------------------------------------
# Dataset loader (Nymeria + EgoHumans, shared schema).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Nymeria dataset loader for EgoPoser-style training (head + L/R wrist 6DoF input).

Produces the __getitem__ contract (sparse / poses_gt / head_trans4x4_global /
root_trans / offset / betas_gt / filename) consumed by the model chain.

Per-seq files consumed (under <dataroot>/<seq>/):
    smplh.npz                      body_pose (T,66) | trans (T,3) | betas (10,)
    wearer_ego.npz       (b mode)  wearer_{head,lwrist,rwrist}_{pos,R}
    wearer_smplh_fk.npz  (a mode)  same field names + joints_pos / joints_R

Config (`opt`) fields:
    phase                'train' | 'test'
    dataroot             list[str]; usually ['dataset/nymeria_extracted/train'] etc.
    window_size          int (e.g. 80)
    input_source         'device' | 'smplh_fk'
    num_input            3 = head + L/R wrist (default); 1 = head-only (18-dim sparse)
    offset               int, passes through to model
    sample_stride        kept for compatibility — must be 1 for Nymeria (already 30 fps)
    val_split_json       optional, path to egoexo_nymeria_split.json (keys: train/val/test)
    val_split_role       'train' | 'val' | 'test' — which subset to use; when set, seqs not in
                         the role are dropped from this dataset's seq list.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import utils_transform

# Repo root (used to locate body model files).
REPO = Path(__file__).resolve().parents[1]


SOURCE_TO_FILE = {
    'device': 'wearer_ego.npz',
    'smplh_fk': 'wearer_smplh_fk.npz',
    'smplh_fk_nymeriaplus': 'wearer_smplh_fk_nymeriaplus.npz',
}

# SMPL-H body joint indices used here (0=root)
J_HEAD, J_LWRIST, J_RWRIST = 15, 20, 21


def _matrot2sixd_np(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6) via first-two-columns flatten (matches utils_transform.matrot2sixd)."""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def _sixd_col_to_matrix_np(s: np.ndarray) -> np.ndarray:
    """(...,6) [col0;col1] -> (...,3,3). Inverse of _matrot2sixd_np for exact rotations."""
    c0 = s[..., 0:3]; c1 = s[..., 3:6]; c2 = np.cross(c0, c1)
    return np.stack([c0, c1, c2], axis=-1)


def _aa2sixd_np(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (..., 3) -> 6D (..., 6) via torch path (delegates to existing utils)."""
    flat = torch.from_numpy(aa.reshape(-1, 3))
    sixd = utils_transform.aa2sixd(flat).numpy()
    return sixd.reshape(*aa.shape[:-1], 6)


def _build_sparse(
    head_pos: np.ndarray, head_R: np.ndarray,
    lw_pos: np.ndarray, lw_R: np.ndarray,
    rw_pos: np.ndarray, rw_R: np.ndarray,
) -> np.ndarray:
    """Construct the EgoPoser 54-dim sparse input, aligned to frames [1:T] (T-1 frames).

    Layout (per row of length 54):
        [0:18]  rotation_global_6d        (head 0:6 | lhand 6:12 | rhand 12:18)
        [18:36] rotation_velocity_6d      (head 18:24 | lhand 24:30 | rhand 30:36)
        [36:45] position_global           (head 36:39 | lhand 39:42 | rhand 42:45)
        [45:54] position_velocity         (head 45:48 | lhand 48:51 | rhand 51:54)
    """
    T = head_pos.shape[0]

    # rotation_global_6d, full T frames
    rg6 = np.stack([
        _matrot2sixd_np(head_R),
        _matrot2sixd_np(lw_R),
        _matrot2sixd_np(rw_R),
    ], axis=1).reshape(T, 18).astype(np.float32)             # (T, 18)

    # rotation_velocity in matrix form: R_prev^T @ R_curr → R_delta, frames [1:T]
    def _rot_vel_6d(R: np.ndarray) -> np.ndarray:
        delta = np.einsum('tij,tjk->tik', R[:-1].swapaxes(-1, -2), R[1:])  # (T-1, 3, 3)
        return _matrot2sixd_np(delta)                                       # (T-1, 6)

    rv6 = np.stack([
        _rot_vel_6d(head_R),
        _rot_vel_6d(lw_R),
        _rot_vel_6d(rw_R),
    ], axis=1).reshape(T - 1, 18).astype(np.float32)         # (T-1, 18)

    # position_global, frames [1:T]
    pos = np.concatenate([head_pos, lw_pos, rw_pos], axis=1)[1:].astype(np.float32)  # (T-1, 9)

    # position_velocity = pos[1:] - pos[:-1], frames [1:T]
    pos_full = np.concatenate([head_pos, lw_pos, rw_pos], axis=1).astype(np.float32)
    pos_vel = (pos_full[1:] - pos_full[:-1])                                          # (T-1, 9)

    sparse = np.concatenate([rg6[1:], rv6, pos, pos_vel], axis=1)                     # (T-1, 54)
    return sparse


def _build_sparse_head_only(head_pos: np.ndarray, head_R: np.ndarray) -> np.ndarray:
    """Head-only sparse input, 18 dims per frame, aligned to frames [1:T] (T-1).

    Layout (per row of length 18):
        [0:6]   head rotation_global_6d
        [6:12]  head rotation_velocity_6d (R_prev^T @ R_curr -> 6d)
        [12:15] head position_global
        [15:18] head position_velocity
    """
    T = head_pos.shape[0]
    rg6 = _matrot2sixd_np(head_R).astype(np.float32)                              # (T, 6)
    delta = np.einsum('tij,tjk->tik', head_R[:-1].swapaxes(-1, -2), head_R[1:])
    rv6 = _matrot2sixd_np(delta).astype(np.float32)                               # (T-1, 6)
    pos = head_pos[1:].astype(np.float32)                                         # (T-1, 3)
    pos_vel = (head_pos[1:] - head_pos[:-1]).astype(np.float32)                   # (T-1, 3)
    sparse = np.concatenate([rg6[1:], rv6, pos, pos_vel], axis=1)                 # (T-1, 18)
    return sparse


def _build_head_trans4x4(head_pos: np.ndarray, head_R: np.ndarray) -> np.ndarray:
    """Pack (T, 4, 4) world->head rigid transforms (frames aligned to head_pos / head_R)."""
    T = head_pos.shape[0]
    out = np.tile(np.eye(4, dtype=np.float32)[None], (T, 1, 1))
    out[:, :3, :3] = head_R
    out[:, :3, 3] = head_pos
    return out


def _compute_exo_rays(
    vitpose_kp: np.ndarray,        # (T, 13, 2) upright pinhole pixel coords
    obs_K: np.ndarray,             # (3, 3) upright pinhole intrinsics
    obs_T_dev_cam: np.ndarray,     # (4, 4) device->camera transform
    obs_head_pos: np.ndarray,      # (T, 3) observer head world position
    obs_head_R: np.ndarray,        # (T, 3, 3) observer head world rotation
    w_head_pos: np.ndarray,        # (T, 3) wearer head world position
    w_head_R: np.ndarray,          # (T, 3, 3) wearer head world rotation
    bbox_valid: np.ndarray,        # (T,) bool
) -> np.ndarray:
    """Compute the EgoExoMoCap exo ray representation.

    Returns (T, 13*3=39) rays canonicalized to the wearer head local frame;
    invalid frames -> zeros.
    """
    T = vitpose_kp.shape[0]
    K = obs_K.astype(np.float64)
    K_inv = np.linalg.inv(K)
    R_dev_cam = obs_T_dev_cam[:3, :3].astype(np.float64)
    t_dev_cam = obs_T_dev_cam[:3, 3].astype(np.float64)

    # Camera world transform per frame: T_world_cam = T_world_device @ T_device_camera
    R_w_cam = np.einsum('tij,jk->tik', obs_head_R.astype(np.float64), R_dev_cam)         # (T, 3, 3)
    t_w_cam = np.einsum('tij,j->ti', obs_head_R.astype(np.float64), t_dev_cam) + obs_head_pos.astype(np.float64)  # (T, 3)

    # Step 1: unproject 2D pixels -> rays in camera frame.
    # K_inv @ (u,v,1)^T has z-component = 1 (K's last row is [0,0,1]).
    uv1 = np.concatenate([vitpose_kp.astype(np.float64), np.ones((T, 13, 1))], axis=-1)   # (T, 13, 3)
    ray_cam = np.einsum('ij,tkj->tki', K_inv, uv1)                                        # (T, 13, 3) cam frame, z=1

    mask = bbox_valid.astype(np.float32)[:, None, None]                                   # (T, 1, 1)

    # Step 2: scale so that z-component (depth along observer optical axis) equals
    # the wearer-observer head distance. This places endpoints on a fronto-parallel
    # plane at depth = ||p_w_head - p_o_head||.
    depth = np.linalg.norm(w_head_pos.astype(np.float64) - obs_head_pos.astype(np.float64), axis=-1)  # (T,)
    ray_cam_scaled = ray_cam * depth[:, None, None]                                       # (T, 13, 3) z=depth

    # Step 3: rotate to world frame and anchor at observer camera world position.
    ray_world_scaled = np.einsum('tij,tkj->tki', R_w_cam, ray_cam_scaled)                 # (T, 13, 3)
    endpoint = ray_world_scaled + t_w_cam[:, None, :]                                     # (T, 13, 3)

    # Step 4: canonicalize to wearer head local frame: r = R_w_head^T @ (endpoint - p_w_head)
    diff = endpoint - w_head_pos[:, None, :].astype(np.float64)                           # (T, 13, 3)
    r_local = np.einsum('tji,tkj->tki', w_head_R.astype(np.float64), diff)                # (T, 13, 3)

    # Mask invalid frames
    r_local = r_local.astype(np.float32) * mask
    return r_local.reshape(T, -1)                                                         # (T, 39)


class Nymeria_Dataset(Dataset):
    def __init__(self, opt: dict):
        self.opt = opt
        self.phase = opt['phase']
        self.window_size = int(opt['window_size'])
        self.input_source = opt.get('input_source', 'smplh_fk')
        if self.input_source not in SOURCE_TO_FILE:
            raise ValueError(f"input_source must be one of {list(SOURCE_TO_FILE)}; got {self.input_source!r}")
        self.tracker_file = SOURCE_TO_FILE[self.input_source]
        # Anchor head pose used for translation reconstruction & exo-ray canonicalization.
        # Default = same as input_source. For 'device' input, set to 'smplh_fk' so the
        # predicted body is anchored at the anatomical joint 15 (skull base) instead of
        # the miniAria glasses position (~15 cm offset).
        self.anchor_source = opt.get('anchor_source', self.input_source)
        if self.anchor_source not in SOURCE_TO_FILE:
            raise ValueError(f"anchor_source must be one of {list(SOURCE_TO_FILE)}; got {self.anchor_source!r}")
        self.anchor_file = SOURCE_TO_FILE[self.anchor_source]
        self.offset = float(opt.get('offset', 0))
        self.include_exo = bool(opt.get('include_exo', False))
        # bbox_source: 'gt' (uses bbox.npz / vitpose.npz / dino_features.npz) or
        # 'egonet' (uses bbox_egonet.npz / vitpose_egonet.npz / dino_features_egonet.npz)
        # for deployment-realistic inference where the bbox is derived from EgoNet
        # predictions instead of GT body pose. The reported results use 'egonet'.
        self.bbox_source = str(opt.get('bbox_source', 'gt'))
        if self.bbox_source not in ('gt', 'egonet'):
            raise ValueError(f"bbox_source must be 'gt'|'egonet'; got {self.bbox_source!r}")
        sample_stride = int(opt.get('sample_stride', 1))
        if sample_stride != 1:
            raise ValueError(f'Nymeria is already 30 fps — sample_stride must be 1, got {sample_stride}')

        # SMPL-H ground-truth filename within each seq dir.
        # Default 'smplh.npz' is user's XSens-fit SMPL-H. Set to 'smplh_nymeriaplus.npz'
        # to swap in NymeriaPlus's official SMPL converted to SMPL-H 66-dim layout.
        self.smplh_file = str(opt.get('smplh_file', 'smplh.npz'))

        # num_input: 3 = head + L/R wrist (default 54-dim sparse), 1 = head-only (18-dim sparse)
        self.num_input = int(opt.get('num_input', 3))
        if self.num_input not in (1, 3):
            raise ValueError(f'num_input must be 1 or 3, got {self.num_input}')

        # Optional train/val split filtering
        val_filter: set[str] | None = None
        role = opt.get('val_split_role')
        split_json = opt.get('val_split_json')
        if role is not None:
            if split_json is None:
                raise ValueError('val_split_role set but val_split_json missing')
            with open(split_json) as f:
                sd = json.load(f)
            if role not in sd:
                raise KeyError(f'role {role!r} not in {split_json}; keys={list(sd.keys())}')
            val_filter = set(sd[role])

        # Build seq list across all dataroots
        roots = opt['dataroot'] if isinstance(opt['dataroot'], (list, tuple)) else [opt['dataroot']]
        seq_dirs: list[Path] = []
        for r in roots:
            r_p = Path(r)
            if not r_p.exists():
                continue
            for d in sorted(r_p.iterdir()):
                if d.is_dir() and (val_filter is None or d.name in val_filter):
                    seq_dirs.append(d)

        # Per-seq cache (dict of arrays). Skip seqs missing required files.
        self.cache: list[dict] = []
        skipped: list[tuple[str, str]] = []
        required_exo = ['observer.npz', 'bbox.npz', 'vitpose.npz', 'dino_features.npz']
        for d in seq_dirs:
            if not (d / self.smplh_file).exists():
                skipped.append((d.name, f'{self.smplh_file} missing'))
                continue
            if not (d / self.tracker_file).exists():
                skipped.append((d.name, f'{self.tracker_file} missing'))
                continue
            if self.anchor_source != self.input_source and not (d / self.anchor_file).exists():
                skipped.append((d.name, f'{self.anchor_file} missing (needed for anchor)'))
                continue
            if self.include_exo:
                missing = [f for f in required_exo if not (d / f).exists()]
                if missing:
                    skipped.append((d.name, f'exo missing: {missing}'))
                    continue
            try:
                entry = self._load_seq(d)
            except Exception as e:
                skipped.append((d.name, f'load failed: {e}'))
                continue
            self.cache.append(entry)

        if not self.cache:
            raise RuntimeError(
                f'No sequences loaded for phase={self.phase}, input_source={self.input_source}, '
                f'roots={roots}'
            )

        self.seq_lengths = np.array([e['n_aligned'] for e in self.cache], dtype=np.int64)  # T-1 per seq
        if self.phase == 'train':
            usable = self.seq_lengths - self.window_size
            usable = np.clip(usable, 0, None)
            if usable.sum() == 0:
                raise RuntimeError('No sequences long enough for window_size')
            self.sample_weights = usable / usable.sum()                                     # for seq sampling
            self.length = int(self.seq_lengths.sum() // self.window_size)                   # nominal epoch
        else:
            self.length = len(self.cache)

        n_seq = len(self.cache)
        n_frames = int(self.seq_lengths.sum())
        if skipped:
            print(f'[Nymeria_Dataset] {self.phase}/{self.input_source}: '
                  f'{n_seq} seqs / {n_frames} aligned frames. Skipped {len(skipped)}: '
                  f'{skipped[:3]}{"..." if len(skipped) > 3 else ""}')
        else:
            print(f'[Nymeria_Dataset] {self.phase}/{self.input_source}: {n_seq} seqs / {n_frames} aligned frames')

    def _load_seq(self, seq_dir: Path) -> dict:
        s = np.load(seq_dir / self.smplh_file)
        body_pose = s['body_pose'].astype(np.float32)        # (T, 66) = root3 | body63
        trans = s['trans'].astype(np.float32)                # (T, 3)
        betas10 = s['betas'].astype(np.float32)              # (10,)
        # Pad 10-dim Nymeria betas to 16 to match AMASS-trained EgoPoser model code
        # (BodyModel + fk() both hardcode 16). Extra dims are zero so the SMPL-H
        # mesh is unchanged.
        betas = np.zeros(16, dtype=np.float32)
        betas[:10] = betas10

        w = np.load(seq_dir / self.tracker_file)
        head_pos = w['wearer_head_pos'].astype(np.float32)
        head_R = w['wearer_head_R'].astype(np.float32)
        lw_pos = w['wearer_lwrist_pos'].astype(np.float32)
        lw_R = w['wearer_lwrist_R'].astype(np.float32)
        rw_pos = w['wearer_rwrist_pos'].astype(np.float32)
        rw_R = w['wearer_rwrist_R'].astype(np.float32)

        # Per-frame feet z (for per-window floor normalization at sample time).
        # Always loads from the smplh_fk file (joints_pos is GT-derived from SMPL FK).
        # Nymeria has wearer_smplh_fk_nymeriaplus.npz; EgoHumans (and other extracts)
        # provide wearer_smplh_fk.npz — fall back so floor-norm-trained models get the
        # same input distribution at zero-shot time.
        fk_for_feet_path = seq_dir / 'wearer_smplh_fk_nymeriaplus.npz'
        if not fk_for_feet_path.exists():
            fk_for_feet_path = seq_dir / 'wearer_smplh_fk.npz'
        if fk_for_feet_path.exists():
            jp = np.load(fk_for_feet_path)['joints_pos']                                     # (T, 22, 3)
            feet_z_all = jp[:, [10, 11], 2].min(axis=-1).astype(np.float32)                  # (T,) min(lfoot, rfoot) per frame
        else:
            feet_z_all = None  # disable floor norm if FK file missing

        # Anchor head pose (used for translation reconstruction in test() and for the
        # head frame in exo-ray canonicalization). Same array as input when sources
        # match; loaded from the FK file when input is 'device' to remove the
        # glasses-vs-skull offset bias from the metric.
        if self.anchor_source == self.input_source:
            anchor_head_pos = head_pos
            anchor_head_R = head_R
        else:
            a = np.load(seq_dir / self.anchor_file)
            anchor_head_pos = a['wearer_head_pos'].astype(np.float32)
            anchor_head_R = a['wearer_head_R'].astype(np.float32)

        T = body_pose.shape[0]
        if any(a.shape[0] != T for a in (trans, head_pos, head_R, lw_pos, lw_R, rw_pos, rw_R,
                                          anchor_head_pos, anchor_head_R)):
            raise ValueError(
                f'frame-count mismatch in {seq_dir.name}: smplh={T}, '
                f'tracker={head_pos.shape[0]}, anchor={anchor_head_pos.shape[0]}'
            )

        if self.num_input == 1:
            sparse = _build_sparse_head_only(head_pos, head_R)                            # (T-1, 18)
        else:
            sparse = _build_sparse(head_pos, head_R, lw_pos, lw_R, rw_pos, rw_R)          # (T-1, 54)
        head_trans4x4 = _build_head_trans4x4(anchor_head_pos[1:], anchor_head_R[1:])      # (T-1, 4, 4)

        poses_6d = _aa2sixd_np(body_pose.reshape(T, 22, 3)).reshape(T, 22 * 6)            # (T, 132)
        poses_gt = poses_6d[1:].astype(np.float32)                                        # (T-1, 132)

        # AMASS-style filename so main_train.test() can split('/')[-3:-1] meaningfully:
        # `.../<split>/<seq_name>/<seq_name>.pkl`. The .pkl is fake (nothing reads it);
        # the trailing 4 chars are stripped by main_train.test() at line 190.
        seq_filename = f'{seq_dir.as_posix()}/{seq_dir.name}.pkl'
        entry = dict(
            seq_name=seq_filename,
            sparse=sparse,
            poses_gt=poses_gt,
            head_trans4x4_global=head_trans4x4,
            root_trans=trans[1:].astype(np.float32),                                       # (T-1, 3)
            betas=betas,                                                                   # (10,)
            n_aligned=sparse.shape[0],
            # Feet z aligned to sparse (i.e., frames [1:T]) for per-window floor norm.
            feet_z=feet_z_all[1:] if feet_z_all is not None else None,                     # (T-1,)
        )

        if self.include_exo:
            obs = np.load(seq_dir / 'observer.npz')
            # bbox_source -> file suffix: gt='' | egonet='_egonet'
            sfx = {'gt': '', 'egonet': '_egonet'}[self.bbox_source]
            bb = np.load(seq_dir / f'bbox{sfx}.npz')
            vp = np.load(seq_dir / f'vitpose{sfx}.npz')
            di = np.load(seq_dir / f'dino_features{sfx}.npz')

            obs_K = obs['observer_K'].astype(np.float32)                                  # (3, 3)
            obs_T_dev_cam = obs['observer_T_dev_cam'].astype(np.float32)                  # (4, 4)
            obs_head_pos = obs['observer_head_pos'].astype(np.float32)                    # (T, 3)
            obs_head_R = obs['observer_head_R'].astype(np.float32)                        # (T, 3, 3)

            bbox_valid = bb['bbox_valid'].astype(bool)                                    # (T,)
            vitpose_kp = vp['vitpose_kp'].astype(np.float32)                              # (T, 13, 2)
            dino_cls = di['dino_cls'].astype(np.float32)                                  # (T, 768)

            T = obs_head_pos.shape[0]
            for arr_name, a in [('obs_head_pos', obs_head_pos), ('obs_head_R', obs_head_R),
                                ('bbox_valid', bbox_valid), ('vitpose_kp', vitpose_kp),
                                ('dino_cls', dino_cls)]:
                if a.shape[0] != T:
                    raise ValueError(f'{seq_dir.name}: {arr_name} has T={a.shape[0]} expected {T}')

            # Use anchor head pose for ray canonicalization so exo rays live in the
            # same wearer-head frame as head_trans4x4 (consistency across the pipeline).
            exo_rays = _compute_exo_rays(
                vitpose_kp, obs_K, obs_T_dev_cam,
                obs_head_pos, obs_head_R,
                anchor_head_pos, anchor_head_R,
                bbox_valid,
            )                                                                             # (T, 39)

            # Slice [1:] to align with sparse / poses_gt
            entry['exo_rays'] = exo_rays[1:]                                              # (T-1, 39)
            entry['dino_cls'] = dino_cls[1:]                                              # (T-1, 768)
            entry['bbox_valid'] = bbox_valid[1:]                                          # (T-1,)

        return entry

    def __len__(self):
        return self.length

    def _make_sample_train(self, entry: dict, frame: int) -> dict:
        ws = self.window_size
        sparse_np = entry['sparse'][frame:frame + ws].copy()                                  # (ws, 54 or 18)
        # Per-window floor normalization: subtract min(feet z within window) from z indices.
        if entry.get('feet_z') is not None:
            floor_z = float(entry['feet_z'][frame:frame + ws].min())
            if self.num_input == 1:
                sparse_np[..., 14] -= floor_z                                                  # head z
            else:
                sparse_np[..., 38] -= floor_z                                                  # head z
                sparse_np[..., 41] -= floor_z                                                  # lwrist z
                sparse_np[..., 44] -= floor_z                                                  # rwrist z
        sparse_w = torch.from_numpy(sparse_np)
        poses_w = torch.from_numpy(entry['poses_gt'][frame:frame + ws])
        head_T = torch.from_numpy(entry['head_trans4x4_global'][[frame + ws - 1]])
        root_T = torch.from_numpy(entry['root_trans'][[frame + ws - 1]])
        ws_dim = sparse_w.shape[0]
        sample = {
            'sparse': sparse_w,                                                             # (ws, 54)
            'poses_gt': poses_w,                                                            # (ws, 132)
            'head_trans4x4_global': head_T,                                                 # (1, 4, 4)
            'root_trans': root_T,                                                           # (1, 3)
            'betas_gt': torch.from_numpy(np.repeat(entry['betas'][None], ws_dim, axis=0)),
            'offset': self.offset,
            'filename': entry['seq_name'],
        }
        if self.include_exo:
            sample['exo_rays'] = torch.from_numpy(entry['exo_rays'][frame:frame + ws])      # (ws, 39)
            sample['dino_cls'] = torch.from_numpy(entry['dino_cls'][frame:frame + ws])     # (ws, 768)
            sample['bbox_valid'] = torch.from_numpy(entry['bbox_valid'][frame:frame + ws]) # (ws,)
        return sample

    def _make_sample_test(self, entry: dict) -> dict:
        T = entry['n_aligned']
        sparse_np = entry['sparse'].copy()                                                    # (T, 54 or 18)
        # At test time, apply floor normalization per non-overlapping inference window
        # (matches training distribution; ws-size chunks consistent with model.test()).
        if entry.get('feet_z') is not None:
            ws = self.window_size
            for s in range(0, T - ws + 1, ws):
                e = s + ws
                floor_z = float(entry['feet_z'][s:e].min())
                if self.num_input == 1:
                    sparse_np[s:e, 14] -= floor_z
                else:
                    sparse_np[s:e, 38] -= floor_z
                    sparse_np[s:e, 41] -= floor_z
                    sparse_np[s:e, 44] -= floor_z
        sparse = torch.from_numpy(sparse_np)
        poses = torch.from_numpy(entry['poses_gt'])
        head_T = torch.from_numpy(entry['head_trans4x4_global'])
        root_T = torch.from_numpy(entry['root_trans'])
        sample = {
            'sparse': sparse,
            'poses_gt': poses,
            'head_trans4x4_global': head_T,
            'root_trans': root_T,
            'betas_gt': torch.from_numpy(np.repeat(entry['betas'][None], T, axis=0)),
            'offset': self.offset,
            'filename': entry['seq_name'],
        }
        if self.include_exo:
            sample['exo_rays'] = torch.from_numpy(entry['exo_rays'])
            sample['dino_cls'] = torch.from_numpy(entry['dino_cls'])
            sample['bbox_valid'] = torch.from_numpy(entry['bbox_valid'])
        return sample

    def __getitem__(self, idx: int):
        if self.phase == 'train':
            seq_idx = int(np.random.choice(len(self.cache), p=self.sample_weights))
            entry = self.cache[seq_idx]
            max_start = entry['n_aligned'] - self.window_size
            frame = int(np.random.randint(0, max_start + 1)) if max_start > 0 else 0
            return self._make_sample_train(entry, frame)
        else:
            return self._make_sample_test(self.cache[idx])
