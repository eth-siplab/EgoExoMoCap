# --------------------------------------------
# Nymeria: 30-fps SMPL-H GT from NymeriaPlus.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Stage 1b: produce a 30-fps SMPL-H output from NymeriaPlus's official SMPL
annotation, on the SAME timestamp grid as the user's existing extract_smplh_30fps.py
output. Saves to dataset/nymeria_extracted/<split>/<seq>/smplh_nymeriaplus.npz,
mirroring smplh.npz's schema (t_ns, trans, body_pose (T,66), betas (10,), gender).

Differences from extract_smplh_30fps.py:
  - Input is <NYMERIA_RAW>/<seq>/body/xdata_smpl_neutral.npz (NP).
  - No XSens / pymomentum / SMPL-H model load.
  - body_pose is downconverted SMPL(69) -> SMPL-H(66): drop the last two SMPL
    joints (L_Hand, R_Hand) which SMPL-H handles via a separate hand model.
  - Static betas = median across NP frames (NP releases per-frame betas).
  - 30-fps resampling = nearest-neighbor on the user's t_ns grid (NP native ~244Hz
    so max NN error <2.1ms, smaller than 33ms frame budget).

Skips sequences that are NymeriaPlus placeholders (8 in train+test).

Usage:
    NYMERIA_SPLIT=test  third_party/nymeria_dataset/.pixi/envs/default/bin/python \\
        prepare_scripts/extract_smplh_30fps_from_nymeriaplus.py
    NYMERIA_SPLIT=train ...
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
from loguru import logger

NYMERIA_ROOT = cfg.NYMERIA_RAW
OUT_BASE = cfg.NYMERIA_EXTRACTED
SPLIT = os.environ.get('NYMERIA_SPLIT', 'test')
OUT_ROOT = OUT_BASE / SPLIT
SPLIT_JSON = cfg.SPLIT_JSON
FORMAT_VERSION = 1
SMPL_FPS = 30
SMPL_DT_NS = int(1e9 / SMPL_FPS)


def _atomic_write(path: Path, write_fn) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        write_fn(f)
    tmp.replace(path)


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(content)
    tmp.replace(path)


def extract_one(seq_name: str, force: bool = False) -> str:
    """Returns one of: 'ok', 'skip_done', 'no_np', 'no_user_meta', 'err'."""
    out_dir = OUT_ROOT / seq_name
    out_smplh = out_dir / 'smplh_nymeriaplus.npz'
    out_meta = out_dir / 'meta_nymeriaplus.json'

    if out_smplh.exists() and out_meta.exists() and not force:
        return 'skip_done'
    out_dir.mkdir(parents=True, exist_ok=True)

    np_path = NYMERIA_ROOT / seq_name / 'body' / 'xdata_smpl_neutral.npz'
    if not np_path.is_file():
        logger.warning(f'{seq_name}: NymeriaPlus SMPL placeholder/missing — skip')
        return 'no_np'

    user_meta_path = out_dir / 'meta.json'
    t0 = time.time()

    if user_meta_path.is_file():
        # Reuse the 30-fps grid already established by extract_smplh_30fps.py.
        user_meta = json.loads(user_meta_path.read_text())
        t_start_ns = int(user_meta['t_start_ns'])
        dt_ns = int(user_meta['dt_ns'])
        T = int(user_meta['n_frames'])
        subject = user_meta.get('subject_name', '_'.join(seq_name.split('_')[2:4]))
        gender_label = user_meta.get('subject_gender_metadata', 'unknown')
        bootstrapped = False
    else:
        # NP-only pipeline: bootstrap meta.json from NP timestamps + Nymeria metadata.json.
        np_data_peek = np.load(np_path, mmap_mode='r')
        np_ts_us = np.asarray(np_data_peek['timestamps'], dtype=np.int64)
        t_first_ns = int(np_ts_us[0]) * 1000
        t_last_ns = int(np_ts_us[-1]) * 1000
        dt_ns = SMPL_DT_NS
        # Align t_start to a 30fps tick (matching what extract_smplh_30fps.py would have produced):
        # tick = floor(t_first / dt) * dt that's >= t_first
        t_start_ns = ((t_first_ns + dt_ns - 1) // dt_ns) * dt_ns
        T = max(0, int((t_last_ns - t_start_ns) // dt_ns))
        if T <= 0:
            logger.error(f'{seq_name}: NP timespan too short')
            return 'err'
        # Subject + gender from Nymeria metadata.json
        nyme_meta = json.loads((NYMERIA_ROOT / seq_name / 'metadata.json').read_text())
        subject = nyme_meta.get('fake_name', '_'.join(seq_name.split('_')[2:4]))
        gender_label = str(nyme_meta.get('participant_gender', 'unknown')).lower()
        bootstrapped = True
    grid_ts_ns = t_start_ns + np.arange(T, dtype=np.int64) * dt_ns
    assert dt_ns == SMPL_DT_NS, f'{seq_name}: unexpected dt_ns={dt_ns}, expected {SMPL_DT_NS}'

    # 2. Load NP SMPL (mmap so we don't blow RAM with 240k-frame npz)
    np_data = np.load(np_path, mmap_mode='r')
    np_ts_us = np.asarray(np_data['timestamps'], dtype=np.int64)
    np_ts_ns = np_ts_us * 1000  # detected unit = microseconds (see audit)

    # 3. Nearest-neighbor map user grid -> NP frame indices
    idx = np.searchsorted(np_ts_ns, grid_ts_ns)
    idx = np.clip(idx, 0, len(np_ts_ns) - 1)
    # Compare to neighbor-1 and pick the closer one
    prev_idx = np.clip(idx - 1, 0, len(np_ts_ns) - 1)
    take_prev = np.abs(np_ts_ns[prev_idx] - grid_ts_ns) < np.abs(np_ts_ns[idx] - grid_ts_ns)
    idx = np.where(take_prev, prev_idx, idx)
    nn_err_ns = np.abs(np_ts_ns[idx] - grid_ts_ns)

    # 4. Slice NP arrays at picked indices
    global_orient = np.asarray(np_data['global_orient'])[idx]   # (T, 3)
    body_pose_full69 = np.asarray(np_data['body_pose'])[idx]    # (T, 69) for SMPL joints 1..23
    transl = np.asarray(np_data['transl'])[idx]                 # (T, 3)
    np_betas_all = np.asarray(np_data['betas'])                 # (N, 10) per-frame

    # 5. SMPL (69) -> SMPL-H (63): drop last 6 dims = SMPL joints 22 (L_Hand) and 23 (R_Hand)
    body_pose_63 = body_pose_full69[:, :63]

    # 6. Compose user-format body_pose = [global_orient | body_pose63] -> (T, 66)
    body_pose_full = np.concatenate(
        [global_orient.astype(np.float32), body_pose_63.astype(np.float32)],
        axis=1,
    )
    transl = transl.astype(np.float32)

    # 7. Static betas = median over all NP frames (NP releases per-frame betas)
    betas_static = np.median(np_betas_all, axis=0).astype(np.float32)
    betas_std = np_betas_all.std(axis=0).max()

    # 8. Save
    def _write(f):
        np.savez_compressed(
            f,
            t_ns=grid_ts_ns,
            trans=transl,
            body_pose=body_pose_full,
            betas=betas_static,
            gender=np.array('neutral'),
        )

    meta_out = {
        'seq_name': seq_name,
        'subject_name': subject,
        'subject_gender_metadata': gender_label,
        't_start_ns': int(t_start_ns),
        'dt_ns': int(SMPL_DT_NS),
        'n_frames': int(T),
        'gender': 'neutral',
        'format_version': FORMAT_VERSION,
        'source': 'nymeriaplus_body_processed',
        'nymeriaplus_native_n_frames': int(len(np_ts_ns)),
        'nymeriaplus_native_dt_us': int(np_ts_us[1] - np_ts_us[0]),
        'nn_resample_error_ns': {
            'min': int(nn_err_ns.min()),
            'max': int(nn_err_ns.max()),
            'median': int(np.median(nn_err_ns)),
        },
        'betas_temporal_std_max': float(betas_std),
        'betas_aggregation': 'median_over_time',
        'body_pose_convention': 'global_orient(3) + SMPL_joints_1_to_21 (63); SMPL joints 22,23 (hand wrists) dropped to match SMPL-H 66-dim format',
    }

    _atomic_write(out_smplh, _write)
    _atomic_write_text(out_meta, json.dumps(meta_out, indent=2))

    # NP-only pipeline: also write canonical meta.json so downstream scripts find it.
    if bootstrapped and not user_meta_path.is_file():
        canonical = {k: meta_out[k] for k in
                     ('seq_name','subject_name','subject_gender_metadata',
                      't_start_ns','dt_ns','n_frames','gender','format_version')}
        _atomic_write_text(user_meta_path, json.dumps(canonical, indent=2))
        # And timestamps.csv mirroring extract_smplh_30fps.py
        csv_text = 'frame_idx,t_ns\n' + '\n'.join(f'{i},{int(t)}' for i, t in enumerate(grid_ts_ns)) + '\n'
        _atomic_write_text(out_dir / 'timestamps.csv', csv_text)

    logger.info(f'{seq_name}: T={T} | NN err median={int(np.median(nn_err_ns))/1e3:.1f}us '
                f'max={int(nn_err_ns.max())/1e3:.1f}us | betas std<= {betas_std:.3f} '
                f'| bootstrapped={bootstrapped} | {time.time()-t0:.1f}s')
    return 'ok'


def _worker(seq_chunk: list[str], force: bool, result_q) -> None:
    for s in seq_chunk:
        try:
            r = extract_one(s, force=force)
        except Exception as e:
            logger.error(f'{s} FAILED: {e}')
            traceback.print_exc()
            r = 'err'
        result_q.put((s, r))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--seqs', nargs='+')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    if args.seqs:
        seqs = args.seqs
    else:
        seqs = json.loads(SPLIT_JSON.read_text())[SPLIT]

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    results = {'ok': 0, 'skip_done': 0, 'no_np': 0, 'no_user_meta': 0, 'err': 0}
    no_np_list: list[str] = []
    no_meta_list: list[str] = []

    if args.workers <= 1:
        for s in seqs:
            try:
                r = extract_one(s, force=args.force)
            except Exception as e:
                logger.error(f'{s} FAILED: {e}')
                traceback.print_exc()
                r = 'err'
            results[r] = results.get(r, 0) + 1
            if r == 'no_np': no_np_list.append(s)
            if r == 'no_user_meta': no_meta_list.append(s)
    else:
        ctx = get_context('spawn')
        q = ctx.Queue()
        chunks: list[list[str]] = [[] for _ in range(args.workers)]
        for i, s in enumerate(seqs):
            chunks[i % args.workers].append(s)
        procs = []
        for chunk in chunks:
            if not chunk: continue
            p_ = ctx.Process(target=_worker, args=(chunk, args.force, q))
            p_.start()
            procs.append(p_)
        for _ in seqs:
            s, r = q.get()
            results[r] = results.get(r, 0) + 1
            if r == 'no_np': no_np_list.append(s)
            if r == 'no_user_meta': no_meta_list.append(s)
        for p_ in procs:
            p_.join()

    logger.info(f'Counts: {results}')
    if no_np_list:
        logger.info(f'no_np (NymeriaPlus placeholders): {no_np_list}')
    if no_meta_list:
        logger.info(f'no_user_meta (user XSens extraction not done): {no_meta_list}')


if __name__ == '__main__':
    main()
