# --------------------------------------------
# EgoHumans pairs: ViTPose + DINOv3 features (stage 3).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""extract_egohumans_pairs_stage3_features.py

Stage 3 (GPU): ViTPose-13 + DINOv3 inference per pair-seq.

Reads observer_full.mp4 + bbox.npz from each pair-seq dir; writes
vitpose.npz (vitpose_kp (T,13,2), vitpose_scores (T,13)) and
dino_features.npz (dino_cls (T,768) float16). Frames where bbox_valid is
False stay as zeros (matching Nymeria convention).

We reuse vitpose_predictor.ViTPosePredictor + dinov3_encoder.DinoV3Encoder
verbatim (HF transformers, identical schema to Nymeria's outputs).

Run multi-GPU (one worker per GPU, processes shard pair-seqs round-robin):
    python \\
        prepare_scripts/extract_egohumans_pairs_stage3_features.py \\
        [--limit N] [--gpus 0,1,2,3] [--batch 64]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

from data_prep import config as cfg

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXTRACTED = cfg.EGOHUMANS_EXTRACTED

INFER_BATCH = 64
N_KP = 13
DINO_DIM = 768
IMG_SIZE = 1408


def _apply_runtime_limits(n_threads: int = 4) -> None:
    n = str(max(1, int(n_threads)))
    for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT']:
        os.environ[k] = n


def atomic_write(path: Path, write_fn) -> None:
    # extension-preserving tmp name for non-cv2 writers (np.savez fine here)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        write_fn(f)
    tmp.replace(path)


def square_crop_padded(frame: np.ndarray, sq: np.ndarray) -> np.ndarray:
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = sq.astype(np.int32)
    side = max(x1 - x0, y1 - y0)
    if side <= 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    out = np.zeros((side, side, 3), dtype=np.uint8)
    sx0 = max(0, -x0); sy0 = max(0, -y0)
    ix0 = max(0, x0);  iy0 = max(0, y0)
    ix1 = min(W, x1);  iy1 = min(H, y1)
    if ix1 > ix0 and iy1 > iy0:
        out[sy0:sy0 + (iy1 - iy0), sx0:sx0 + (ix1 - ix0)] = frame[iy0:iy1, ix0:ix1]
    return out


def process_one(pair_dir: Path, vit, dino, log_every: int = 500) -> str:
    import imageio.v2 as imageio
    import torch
    from PIL import Image

    mp4 = pair_dir / 'observer_full.mp4'
    bbox_npz = pair_dir / 'bbox.npz'
    if not mp4.exists() or not bbox_npz.exists():
        return 'skip-missing-inputs'

    out_vit = pair_dir / 'vitpose.npz'
    out_dino = pair_dir / 'dino_features.npz'
    if out_vit.exists() and out_dino.exists():
        return 'skip-existing'

    bbox = np.load(bbox_npz)
    bbox_xyxy = bbox['bbox_xyxy']
    bbox_sq = bbox['bbox_xyxy_square']
    bbox_valid = bbox['bbox_valid']
    T = int(len(bbox_valid))

    kp_xy = np.zeros((T, N_KP, 2), dtype=np.float32)
    kp_sc = np.zeros((T, N_KP), dtype=np.float32)
    cls_feat = np.zeros((T, DINO_DIM), dtype=np.float16)

    reader = imageio.get_reader(str(mp4), 'ffmpeg')

    batch_imgs: list = []
    batch_boxes: list = []
    batch_crops: list = []
    batch_idxs: list = []

    def flush():
        if not batch_idxs:
            return
        kp_results = vit.batch(batch_imgs, batch_boxes)
        cls = dino.batch_cls(batch_crops).to(torch.float16).cpu().numpy()
        for i, idx in enumerate(batch_idxs):
            kp_xy[idx] = kp_results[i].xy[0]
            kp_sc[idx] = kp_results[i].scores[0]
            cls_feat[idx] = cls[i]
        batch_imgs.clear(); batch_boxes.clear(); batch_crops.clear(); batch_idxs.clear()

    n_valid = 0
    for i, frame in enumerate(reader):
        if i >= T:
            break
        if not bool(bbox_valid[i]):
            continue
        batch_imgs.append(frame)
        batch_boxes.append(bbox_xyxy[i:i + 1])
        batch_crops.append(Image.fromarray(square_crop_padded(frame, bbox_sq[i])))
        batch_idxs.append(i)
        n_valid += 1
        if len(batch_idxs) >= INFER_BATCH:
            flush()
    flush()
    reader.close()

    atomic_write(out_vit, lambda f: np.savez_compressed(f,
                  vitpose_kp=kp_xy, vitpose_scores=kp_sc))
    atomic_write(out_dino, lambda f: np.savez_compressed(f,
                  dino_cls=cls_feat))
    return f'{n_valid}/{T} valid'


def worker(gpu: int, shard_dirs: list[str], shard_id: int, total_shards: int):
    _apply_runtime_limits(2)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    # imports AFTER setting CUDA_VISIBLE_DEVICES
    sys.path.insert(0, str(REPO))
    import torch
    from vitpose_predictor import ViTPosePredictor
    from dinov3_encoder import DinoV3Encoder

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'[worker {shard_id}/{total_shards} gpu={gpu}] loading models on {device}',
          flush=True)
    vit = ViTPosePredictor(device=device, dtype=torch.float32)
    dino = DinoV3Encoder(device=device, dtype=torch.float32)

    t0 = time.time()
    n_ok = 0; n_fail = 0; n_skip = 0
    for i, pd_str in enumerate(shard_dirs):
        pd = Path(pd_str)
        try:
            msg = process_one(pd, vit, dino)
            if msg.startswith('skip'):
                n_skip += 1
            else:
                n_ok += 1
            if (i + 1) % 20 == 0 or i == 0:
                el = time.time() - t0
                rate = (i + 1) / el
                eta = (len(shard_dirs) - (i + 1)) / max(rate, 1e-9) / 60
                print(f'[worker {shard_id} gpu={gpu}] {i+1}/{len(shard_dirs)} '
                      f'{pd.name} | {msg} | rate={rate:.2f}/s eta={eta:.1f}m',
                      flush=True)
        except Exception as e:
            n_fail += 1
            print(f'[worker {shard_id} gpu={gpu}] {pd.name} FAIL: {e}', flush=True)
            traceback.print_exc()
    el = time.time() - t0
    print(f'[worker {shard_id} gpu={gpu}] DONE ok={n_ok} fail={n_fail} skip={n_skip} ({el/60:.1f}m)',
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--shuffle', action='store_true')
    args = ap.parse_args()

    pair_dirs = sorted(d for d in EXTRACTED.iterdir() if d.is_dir())
    if args.limit:
        pair_dirs = pair_dirs[:args.limit]
    if args.shuffle:
        import random
        random.Random(0).shuffle(pair_dirs)
    print(f'[stage3] {len(pair_dirs)} pair-seqs')

    gpus = [int(g) for g in args.gpus.split(',') if g.strip()]
    n_shards = len(gpus)
    # round-robin shard so similar subseqs spread across GPUs
    shards = [[] for _ in range(n_shards)]
    for i, pd in enumerate(pair_dirs):
        shards[i % n_shards].append(str(pd))

    ctx = get_context('spawn')
    procs = []
    for s, (gpu, shard) in enumerate(zip(gpus, shards)):
        p = ctx.Process(target=worker, args=(gpu, shard, s, n_shards))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    print('[stage3] all workers exited.')


if __name__ == '__main__':
    main()
