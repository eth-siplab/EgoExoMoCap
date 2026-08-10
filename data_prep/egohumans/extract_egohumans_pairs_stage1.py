# --------------------------------------------
# EgoHumans -> wearer/observer pair sequences (stage 1).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""extract_egohumans_pairs_stage1.py

Stage 1 (CPU + light GPU for SMPL FK) of EgoHumans -> EgoExoMoCap pairwise extraction.

For each EgoHumans subseq, emit ordered (wearer, observer) Aria pairs as
sequence directories under dataset/egohumans_extracted/<scene>_<subseq>__w<W>_o<O>/,
each containing the same schema as dataset/nymeria_extracted/* sequences.

Stage 1 files per pair-seq:
    meta.json, timestamps.csv, wearer_ego.npz, wearer_smplh_fk.npz,
    observer.npz, smplh.npz

Conventions (see chat-locked design):
- World = aria01 local SLAM frame per subseq (anchor)
- SMPL fits in processed_data/smpl/ are already in this world
- Per-frame calib.txt extrinsic is in EACH aria's own local frame; we right-multiply
  by coord_xform[aria] = inv(colmap_from_aria[aria]) @ colmap_from_aria[aria01]
- 20 Hz native, dt_ns = 50_000_000
- SMPL (24 joints) -> SMPL-H body 22 by dropping joints 22,23 (lhand,rhand axis-angle)
- observer.npz: T_dev_cam = identity; observer_head_pose = cam pose
- observer.observer_K = upright 90deg CW pinhole, f=704

Run:
    python \\
        prepare_scripts/extract_egohumans_pairs_stage1.py [--limit N] [--scenes 04_basketball]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import traceback
from pathlib import Path

from data_prep import config as cfg

import numpy as np
import torch
from human_body_prior.body_model.body_model import BodyModel
from human_body_prior.tools.rotation_tools import aa2matrot, local2global_pose


REPO = Path(__file__).resolve().parents[1]
EH_ROOT = cfg.EGOHUMANS_ROOT
OUT_ROOT = cfg.EGOHUMANS_EXTRACTED
SMPLH_NEUTRAL = REPO / 'third_party' / 'body_models' / 'smplh' / 'SMPLH_NEUTRAL.npz'

ANCHOR = 'aria01'
EH_FPS = 20
DT_NS = int(1_000_000_000 // EH_FPS)  # 50_000_000

F_UPRIGHT = 704.0
IMG_SIZE = 1408
CXCY = (IMG_SIZE - 1) / 2.0  # 703.5
# upright K mirrors extract_observer_features.py:99-108 (Nymeria convention)
K_UPRIGHT = np.array([
    [0.0, -F_UPRIGHT, CXCY],
    [F_UPRIGHT, 0.0, CXCY],
    [0.0, 0.0, 1.0],
], dtype=np.float32)

J_HEAD, J_LWRIST, J_RWRIST = 15, 20, 21
SCENES = ['01_tagging', '02_lego', '03_fencing', '04_basketball',
          '05_volleyball', '06_badminton', '07_tennis']


# ----------------------------------------------------------------------
# Parsers
# ----------------------------------------------------------------------

def parse_calib_txt(path: Path) -> dict:
    """Parse EgoHumans aria calib.txt. Returns dict with rgb/left/right entries,
    each (intrinsics(15,), extrinsic_w2c_44).
    Mirrors egohumans/lib/datasets/aria_human.py:read_calibration.
    """
    with open(path) as f:
        lines = [ln.strip() for ln in f.readlines()][1:]  # drop header
    if len(lines) != 7:
        raise ValueError(f'{path}: expected 7 lines, got {len(lines)}')
    person_id = lines[0]

    def _parse_one(intr_line: str, ext_line: str):
        intr = np.asarray([float(x) for x in intr_line.split()], dtype=np.float64)
        if intr.shape[0] != 15:
            raise ValueError(f'{path}: intrinsics has {intr.shape[0]} values, expected 15')
        ext34 = np.asarray([float(x) for x in ext_line.split()],
                           dtype=np.float64).reshape(4, 3).T  # (3, 4)
        ext44 = np.concatenate([ext34, [[0, 0, 0, 1]]], axis=0)
        return intr, ext44

    return {
        'person_id': person_id,
        'rgb':   _parse_one(lines[1], lines[2]),
        'left':  _parse_one(lines[3], lines[4]),
        'right': _parse_one(lines[5], lines[6]),
    }


def discover_subseqs(scene_filter: list[str] | None = None):
    scenes = SCENES if not scene_filter else [s for s in SCENES if s in scene_filter]
    out = []
    for scene in scenes:
        sdir = EH_ROOT / scene
        if not sdir.is_dir():
            continue
        for sub in sorted(sdir.iterdir()):
            if not sub.is_dir() or sub.name.startswith('.'):
                continue
            # require essential subdirs
            if not (sub / 'colmap' / 'workplace' /
                    'colmap_from_aria_transforms.pkl').exists():
                continue
            if not (sub / 'ego').is_dir() or not (sub / 'processed_data' / 'smpl').is_dir():
                continue
            out.append((scene, sub.name, sub))
    return out


def load_subseq(sub_dir: Path) -> dict | None:
    """Build per-subseq data: aria names, per-aria per-frame RGB extrinsic in
    unified (aria01) world frame, SMPL trajectories, frame count.
    Returns None if subseq is unusable.
    """
    ego_dir = sub_dir / 'ego'
    aria_names = sorted([d.name for d in ego_dir.iterdir()
                         if d.is_dir() and d.name.startswith('aria')])
    if ANCHOR not in aria_names:
        return None
    if len(aria_names) < 2:
        return None  # need >=2 arias to form a pair

    with open(sub_dir / 'colmap' / 'workplace' /
              'colmap_from_aria_transforms.pkl', 'rb') as f:
        cf = pickle.load(f)
    # restrict to arias that exist both on disk and in cf
    aria_names = [a for a in aria_names if a in cf]
    if len(aria_names) < 2 or ANCHOR not in aria_names:
        return None
    primary = cf[ANCHOR]
    coord_xform = {a: np.linalg.inv(cf[a]) @ primary for a in aria_names}  # 4x4

    # frame count from first aria's calib dir
    calib0 = ego_dir / aria_names[0] / 'calib'
    frame_ids = sorted([int(p.stem) for p in calib0.glob('*.txt')])
    if not frame_ids:
        return None
    T_calib = len(frame_ids)

    # SMPL count
    smpl_dir = sub_dir / 'processed_data' / 'smpl'
    smpl_files = sorted(smpl_dir.glob('*.npy'),
                        key=lambda p: int(p.stem))
    T_smpl = len(smpl_files)
    if T_smpl == 0:
        return None
    Tu = min(T_calib, T_smpl)

    # per-aria per-frame RGB extrinsic in aria01 frame
    extr_w2c_rgb = {}
    intr_rgb = {}
    for a in aria_names:
        cdir = ego_dir / a / 'calib'
        cdir_files = sorted(cdir.glob('*.txt'), key=lambda p: int(p.stem))
        if len(cdir_files) < Tu:
            # aria has fewer frames than minimum — clip Tu
            Tu = min(Tu, len(cdir_files))
        cx = coord_xform[a]  # aria01 -> ariaXX local
        arr = np.zeros((Tu, 4, 4), dtype=np.float64)
        for fi in range(Tu):
            c = parse_calib_txt(cdir_files[fi])
            ext_raw = c['rgb'][1]              # world(local ariaXX) -> cam
            arr[fi] = ext_raw @ cx              # now world(aria01) -> cam
            if fi == 0:
                intr_rgb[a] = c['rgb'][0]
        extr_w2c_rgb[a] = arr

    # SMPL: load each frame, gather per aria
    smpl_per_aria = {
        a: {
            'transl': np.zeros((Tu, 3), np.float32),
            'global_orient': np.zeros((Tu, 3), np.float32),
            'body_pose': np.zeros((Tu, 69), np.float32),
            'betas': np.zeros((10,), np.float32),
            'valid': np.zeros((Tu,), np.bool_),
        } for a in aria_names
    }
    last_seen_betas = {a: None for a in aria_names}
    for fi in range(Tu):
        d = np.load(smpl_files[fi], allow_pickle=True).item()
        for a in aria_names:
            if a not in d:
                continue
            entry = d[a]
            try:
                smpl_per_aria[a]['transl'][fi] = entry['transl']
                smpl_per_aria[a]['global_orient'][fi] = entry['global_orient']
                smpl_per_aria[a]['body_pose'][fi] = entry['body_pose']
                last_seen_betas[a] = entry['betas']
                smpl_per_aria[a]['valid'][fi] = True
            except Exception:
                pass
    for a in aria_names:
        if last_seen_betas[a] is not None:
            smpl_per_aria[a]['betas'] = last_seen_betas[a].astype(np.float32)

    return {
        'aria_names': aria_names,
        'T': Tu,
        'extr_w2c_rgb': {a: arr[:Tu] for a, arr in extr_w2c_rgb.items()},
        'intr_rgb': intr_rgb,
        'smpl': smpl_per_aria,
    }


# ----------------------------------------------------------------------
# FK: SMPL -> SMPL-H body 22 joints (pos + global R)
# ----------------------------------------------------------------------

def fk_aria(smpl: dict, bm: BodyModel, device: torch.device, batch: int = 256):
    """Run SMPL-H FK on one aria's SMPL trajectory.

    SMPL pose layout: [global_orient(3) | body_pose(69 = 23 joints x 3)]. SMPL's
    joints 22, 23 are lhand/rhand and have no useful articulation. SMPL-H body
    pose covers root + 21 body joints = 66 dims. We feed [global_orient(3) |
    body_pose[:, :63]] which is exactly the first 21 body joints, identical to
    SMPL-H body topology up to (and excluding) hand articulation.
    """
    T = smpl['transl'].shape[0]
    root_orient = smpl['global_orient']                  # (T, 3)
    pose_body = smpl['body_pose'][:, :63]                # (T, 63) -> 21 body joints
    trans = smpl['transl']                                # (T, 3)
    betas = smpl['betas']                                 # (10,)

    joints_pos = np.zeros((T, 22, 3), np.float32)
    joints_R = np.zeros((T, 22, 3, 3), np.float32)
    kintree = bm.kintree_table[0].long()[:22]

    for s in range(0, T, batch):
        e = min(s + batch, T)
        B = e - s
        ro = torch.from_numpy(root_orient[s:e]).to(device)
        pb = torch.from_numpy(pose_body[s:e]).to(device)
        tr = torch.from_numpy(trans[s:e]).to(device)
        bt = torch.from_numpy(betas).to(device).unsqueeze(0).expand(B, -1)
        out = bm(root_orient=ro, pose_body=pb, betas=bt, trans=tr)
        joints_pos[s:e] = out.Jtr[:, :22, :].cpu().numpy()

        # body 22 axis-angle = [root | 21 body joints]
        aa_22 = torch.cat([ro.unsqueeze(1), pb.reshape(B, 21, 3)], dim=1)  # (B, 22, 3)
        local_R = aa2matrot(aa_22.reshape(-1, 3)).reshape(B, 22, 9)
        global_R = local2global_pose(local_R, kintree)
        joints_R[s:e] = global_R.cpu().numpy()

    return joints_pos, joints_R


# ----------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------

def atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    # pass file object so np.savez doesn't auto-append .npz to the tmp name
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w') as f:
        f.write(content)
    tmp.replace(path)


def write_pair(out_dir: Path, scene: str, subname: str, wearer: str,
               observer: str, data: dict, fk_cache: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    T = data['T']
    t_ns = (np.arange(T, dtype=np.int64) * DT_NS)

    # meta.json
    meta = {
        'seq_name': out_dir.name,
        'subject_name': wearer,
        'subject_gender_metadata': 'unknown',
        't_start_ns': 0,
        'dt_ns': DT_NS,
        'n_frames': int(T),
        'gender': 'neutral',
        'format_version': 1,
        'source_dataset': 'egohumans',
        'source_scene': scene,
        'source_subseq': subname,
        'wearer_aria': wearer,
        'observer_aria': observer,
        'world_frame': f'{ANCHOR}_local',
    }
    atomic_write_text(out_dir / 'meta.json', json.dumps(meta, indent=2))

    # timestamps.csv
    lines = ['frame_idx,t_ns']
    lines.extend(f'{i},{int(t_ns[i])}' for i in range(T))
    atomic_write_text(out_dir / 'timestamps.csv', '\n'.join(lines) + '\n')

    # wearer FK
    jpos, jR = fk_cache[wearer]

    atomic_savez(
        out_dir / 'wearer_smplh_fk.npz',
        wearer_head_pos=jpos[:, J_HEAD],
        wearer_head_R=jR[:, J_HEAD],
        wearer_lwrist_pos=jpos[:, J_LWRIST],
        wearer_lwrist_R=jR[:, J_LWRIST],
        wearer_rwrist_pos=jpos[:, J_RWRIST],
        wearer_rwrist_R=jR[:, J_RWRIST],
        joints_pos=jpos,
        joints_R=jR,
    )
    # wearer_ego.npz: in EgoHumans we don't have separate IMU devices on
    # head/wrists, so this is the same signal as wearer_smplh_fk's head/wrist.
    atomic_savez(
        out_dir / 'wearer_ego.npz',
        wearer_head_pos=jpos[:, J_HEAD],
        wearer_head_R=jR[:, J_HEAD],
        wearer_lwrist_pos=jpos[:, J_LWRIST],
        wearer_lwrist_R=jR[:, J_LWRIST],
        wearer_rwrist_pos=jpos[:, J_RWRIST],
        wearer_rwrist_R=jR[:, J_RWRIST],
    )

    # observer.npz: head pose = inverse of (world_aria01 -> cam) extrinsic
    ext = data['extr_w2c_rgb'][observer]                          # (T, 4, 4) np.float64
    T_cam2world = np.linalg.inv(ext).astype(np.float32)           # (T, 4, 4)
    atomic_savez(
        out_dir / 'observer.npz',
        observer_head_pos=T_cam2world[:, :3, 3].copy(),
        observer_head_R=T_cam2world[:, :3, :3].copy(),
        observer_K=K_UPRIGHT.copy(),
        observer_T_dev_cam=np.eye(4, dtype=np.float32),
        observer_img_size=np.array([IMG_SIZE, IMG_SIZE], dtype=np.int32),
    )

    # smplh.npz: WEARER body — this is the prediction target. (Nymeria convention:
    # smplh.npz is the wearer's body, observer.npz holds the third-party camera.
    # In our terminology, wearer = the one being looked at = body to predict.)
    smpl_w = data['smpl'][wearer]
    # body_pose (T, 66) = [global_orient(3) | body_pose[:, :63] reshaped]
    body_pose_66 = np.concatenate([
        smpl_w['global_orient'][:, None, :],
        smpl_w['body_pose'][:, :63].reshape(T, 21, 3),
    ], axis=1).reshape(T, 66).astype(np.float32)
    atomic_savez(
        out_dir / 'smplh.npz',
        t_ns=t_ns,
        trans=smpl_w['transl'].astype(np.float32),
        body_pose=body_pose_66,
        betas=smpl_w['betas'].astype(np.float32),
        gender=np.array('neutral'),
    )


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None,
                        help='process only first N subseqs (testing)')
    parser.add_argument('--scenes', type=str, default=None,
                        help='comma-separated subset of scenes (default: all 7)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--skip-existing', action='store_true',
                        help='skip pair-seqs whose meta.json already exists')
    args = parser.parse_args()

    scene_filter = args.scenes.split(',') if args.scenes else None

    device = torch.device(args.device)
    bm = BodyModel(bm_fname=str(SMPLH_NEUTRAL), num_betas=10).to(device)
    bm.eval()

    subseqs = discover_subseqs(scene_filter)
    if args.limit:
        subseqs = subseqs[:args.limit]
    print(f'[stage1] found {len(subseqs)} subseqs (scenes={scene_filter or "all"})')

    n_ok = 0
    n_skip = 0
    n_fail = 0
    n_pairs = 0
    for i, (scene, subname, subdir) in enumerate(subseqs):
        print(f'[{i+1}/{len(subseqs)}] {scene}/{subname}', flush=True)
        try:
            data = load_subseq(subdir)
        except Exception as e:
            print(f'  LOAD-FAIL: {e}')
            traceback.print_exc()
            n_fail += 1
            continue
        if data is None:
            print(f'  SKIP (insufficient data)')
            n_skip += 1
            continue

        # FK once per aria; reused across all pairs where that aria is wearer
        fk_cache = {}
        with torch.no_grad():
            for a in data['aria_names']:
                fk_cache[a] = fk_aria(data['smpl'][a], bm, device, batch=args.batch)

        # Only allow arias with >=50% valid SMPL frames as WEARERS. Observer
        # only needs a camera, so any aria with calib can serve as observer.
        wearer_candidates = [a for a in data['aria_names']
                             if data['smpl'][a]['valid'].mean() >= 0.5]
        skipped_as_wearer = set(data['aria_names']) - set(wearer_candidates)
        if skipped_as_wearer:
            print(f'  skip-as-wearer (no SMPL fit): {sorted(skipped_as_wearer)}',
                  flush=True)

        # write each ordered pair (wearer != observer; wearer must have SMPL)
        wrote_any = False
        for w in wearer_candidates:
            for o in data['aria_names']:
                if w == o:
                    continue
                pair_name = f'{scene}_{subname}__w{w}_o{o}'
                out_dir = OUT_ROOT / pair_name
                if args.skip_existing and (out_dir / 'meta.json').exists():
                    continue
                try:
                    write_pair(out_dir, scene, subname, w, o, data, fk_cache)
                    n_pairs += 1
                    wrote_any = True
                except Exception as e:
                    print(f'  pair {w}->{o} FAIL: {e}')
                    traceback.print_exc()
        if wrote_any:
            n_ok += 1

    print(f'\n=== stage1 summary ===')
    print(f'subseqs ok={n_ok}  skipped={n_skip}  failed={n_fail}  total={len(subseqs)}')
    print(f'pair-seqs written: {n_pairs}')


if __name__ == '__main__':
    main()
