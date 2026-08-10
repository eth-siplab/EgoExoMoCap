# --------------------------------------------
# Nymeria: head + wrist 6DoF via SMPL-H FK.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Extract head + L/R wrist 6DoF from SMPL-H ground-truth body pose (option (a)).

Inputs (per seq):
    dataset/nymeria_extracted/<split>/<seq>/smplh.npz
        trans (T,3), body_pose (T,66) = [root3 | body63], betas (10,), gender

Outputs (per seq):
    dataset/nymeria_extracted/<split>/<seq>/wearer_smplh_fk.npz
        # 3-joint fields mirror wearer_ego.npz schema (device vs FK swap by filename)
        wearer_head_pos (T,3),   wearer_head_R (T,3,3),
        wearer_lwrist_pos (T,3), wearer_lwrist_R (T,3,3),
        wearer_rwrist_pos (T,3), wearer_rwrist_R (T,3,3)
        # 22-body-joint arrays for position / rotation losses
        joints_pos (T,22,3), joints_R (T,22,3,3)

Run with the egoposer conda env (has human_body_prior).

    python \\
        prepare_scripts/extract_wearer_smplh_fk.py [--split train|test|both]
"""
from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

from data_prep import config as cfg

import numpy as np
import torch
from human_body_prior.body_model.body_model import BodyModel
from human_body_prior.tools.rotation_tools import aa2matrot, local2global_pose

REPO = Path(__file__).resolve().parents[1]
EXTRACTED = cfg.NYMERIA_EXTRACTED
SMPLH_NEUTRAL = REPO / 'third_party' / 'body_models' / 'smplh' / 'SMPLH_NEUTRAL.npz'

# SMPL-H body joint indices
J_HEAD, J_LWRIST, J_RWRIST = 15, 20, 21

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger('extract_wearer_smplh_fk')


def atomic_write(path: Path, write_fn) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        write_fn(f)
    tmp.replace(path)


def fk_one_seq(seq_dir: Path, bm: BodyModel, device: torch.device, batch: int,
               input_smplh: str = 'smplh.npz') -> dict:
    d = np.load(seq_dir / input_smplh)
    body_pose = torch.from_numpy(d['body_pose']).to(device)        # (T, 66)
    trans = torch.from_numpy(d['trans']).to(device)                # (T, 3)
    betas = torch.from_numpy(d['betas']).to(device)                # (10,)
    T = body_pose.shape[0]

    # Output buffers (CPU, fp32)
    joints_pos = np.zeros((T, 22, 3), dtype=np.float32)
    joints_R = np.zeros((T, 22, 3, 3), dtype=np.float32)

    kintree = bm.kintree_table[0].long()[:22]  # body only (drop hand joints)

    for s in range(0, T, batch):
        e = min(s + batch, T)
        bp = body_pose[s:e]                                         # (B, 66)
        tr = trans[s:e]                                             # (B, 3)
        B = bp.shape[0]
        betas_b = betas.unsqueeze(0).expand(B, -1)                  # (B, 10)

        out = bm(
            root_orient=bp[:, :3],
            pose_body=bp[:, 3:66],
            betas=betas_b,
            trans=tr,
        )
        # Joint world positions (SMPL-H body has 22 body joints)
        Jtr = out.Jtr[:, :22, :]                                    # (B, 22, 3)

        # Joint world rotation matrices via local→global (body only, 22 joints)
        local_R = aa2matrot(bp.reshape(-1, 3)).reshape(B, 22, 9)    # (B, 22, 9)
        global_R = local2global_pose(local_R, kintree)              # (B, 22, 3, 3)

        joints_pos[s:e] = Jtr.cpu().numpy()
        joints_R[s:e] = global_R.cpu().numpy()

    return dict(
        wearer_head_pos=joints_pos[:, J_HEAD],
        wearer_head_R=joints_R[:, J_HEAD],
        wearer_lwrist_pos=joints_pos[:, J_LWRIST],
        wearer_lwrist_R=joints_R[:, J_LWRIST],
        wearer_rwrist_pos=joints_pos[:, J_RWRIST],
        wearer_rwrist_R=joints_R[:, J_RWRIST],
        joints_pos=joints_pos,
        joints_R=joints_R,
    )


def extract_one(seq_dir: Path, bm: BodyModel, device: torch.device, batch: int, force: bool,
                input_smplh: str = 'smplh.npz',
                output_fk: str = 'wearer_smplh_fk.npz') -> None:
    out = seq_dir / output_fk
    if out.exists() and not force:
        logger.info(f'{seq_dir.name}: exists, skip')
        return
    if not (seq_dir / input_smplh).exists():
        logger.warning(f'{seq_dir.name}: {input_smplh} missing, skip')
        return
    arrays = fk_one_seq(seq_dir, bm, device, batch, input_smplh=input_smplh)
    atomic_write(out, lambda f: np.savez_compressed(f, **arrays))
    logger.info(f'{seq_dir.name}: wrote {out.name} (T={arrays["wearer_head_pos"].shape[0]})')


def iter_seqs(split: str):
    if split in ('train', 'test'):
        roots = [EXTRACTED / split]
    else:
        roots = [EXTRACTED / 'train', EXTRACTED / 'test']
    for root in roots:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if d.is_dir():
                yield d


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--split', default='both', choices=['train', 'test', 'both'])
    p.add_argument('--seqs', nargs='+', help='Specific seq names (override --split)')
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    p.add_argument('--input-smplh', default='smplh.npz',
                   help='input SMPL-H file under each seq dir (e.g. smplh_nymeriaplus.npz)')
    p.add_argument('--output-fk', default='wearer_smplh_fk.npz',
                   help='output FK file under each seq dir (e.g. wearer_smplh_fk_nymeriaplus.npz)')
    args = p.parse_args()

    if not SMPLH_NEUTRAL.exists():
        logger.error(f'SMPL-H neutral model not found at {SMPLH_NEUTRAL}')
        sys.exit(1)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    logger.info(f'device={device}, model={SMPLH_NEUTRAL}')

    bm = BodyModel(bm_fname=str(SMPLH_NEUTRAL), num_betas=10).to(device)
    bm.eval()
    for p_ in bm.parameters():
        p_.requires_grad_(False)

    if args.seqs:
        seq_dirs = []
        for name in args.seqs:
            for split in ('train', 'test'):
                cand = EXTRACTED / split / name
                if cand.exists():
                    seq_dirs.append(cand)
                    break
            else:
                logger.warning(f'{name}: not found in train/ or test/')
    else:
        seq_dirs = list(iter_seqs(args.split))

    logger.info(f'processing {len(seq_dirs)} sequences')
    with torch.no_grad():
        for sd in seq_dirs:
            try:
                extract_one(sd, bm, device, args.batch, args.force,
                            input_smplh=args.input_smplh, output_fk=args.output_fk)
            except Exception as e:
                logger.error(f'{sd.name} FAILED: {e}')
                traceback.print_exc()


if __name__ == '__main__':
    main()
