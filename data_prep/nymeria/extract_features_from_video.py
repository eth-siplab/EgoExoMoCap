# --------------------------------------------
# Nymeria: ViTPose + DINOv3 features from the observer video.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Phase B (GPU only): batched ViTPose + DINOv3 inference reading from
the cached `observer_full.mp4` produced by `extract_observer_video.py`.

Per-seq inputs:
  dataset/nymeria_extracted/<seq>/observer_full.mp4
  dataset/nymeria_extracted/<seq>/bbox.npz

Per-seq outputs:
  dataset/nymeria_extracted/<seq>/vitpose.npz
    vitpose_kp     (T, 13, 2) float32 — pixel coords in the upright 1408x1408 frame
    vitpose_scores (T, 13)    float32
  dataset/nymeria_extracted/<seq>/dino_features.npz
    dino_cls       (T, 768)   float16 — CLS from square crop padded to image edge

Frames where bbox_valid==False keep zeros and are skipped through the GPU.

Decoupling lets us saturate the GPUs: video decode and bbox lookups are cheap,
so we batch 64 frames at a time per worker.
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
import torch
from loguru import logger
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPLIT = os.environ.get('NYMERIA_SPLIT', 'test')  # set NYMERIA_SPLIT=train before launch
OUT_ROOT = cfg.NYMERIA_EXTRACTED / SPLIT
SPLIT_JSON = cfg.SPLIT_JSON

INFER_BATCH = 64
N_KEYPOINTS = 13
DINO_DIM = 768
PINHOLE_W = PINHOLE_H = 1408


def _apply_runtime_limits(n_threads: int = 4) -> None:
    n = str(max(1, int(n_threads)))
    for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT']:
        os.environ[k] = n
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


def square_crop_padded(frame: np.ndarray, sq: np.ndarray) -> np.ndarray:
    """Crop sq=[x0,y0,x1,y1] (may be slightly outside image) and zero-pad to a square."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = sq.astype(np.int32)
    side = max(x1 - x0, y1 - y0)
    out = np.zeros((side, side, 3), dtype=np.uint8)
    sx0 = max(0, -x0); sy0 = max(0, -y0)
    ix0 = max(0, x0);  iy0 = max(0, y0)
    ix1 = min(W, x1);  iy1 = min(H, y1)
    if ix1 > ix0 and iy1 > iy0:
        out[sy0:sy0 + (iy1 - iy0), sx0:sx0 + (ix1 - ix0)] = frame[iy0:iy1, ix0:ix1]
    return out


def process_one(seq_name: str, device: str, force: bool = False) -> bool:
    out_dir = OUT_ROOT / seq_name
    mp4 = out_dir / 'observer_full.mp4'
    bbox_npz = out_dir / 'bbox.npz'
    if not mp4.exists() or not bbox_npz.exists():
        logger.error(f'{seq_name}: Phase A outputs missing')
        return False

    targets = {
        'vitpose': out_dir / 'vitpose.npz',
        'dino':    out_dir / 'dino_features.npz',
    }
    if all(p.exists() for p in targets.values()) and not force:
        logger.info(f'{seq_name}: Phase B outputs present, skipping')
        return True

    from vitpose_predictor import ViTPosePredictor
    from dinov3_encoder import DinoV3Encoder
    import imageio.v2 as imageio

    t0 = time.time()
    bbox = np.load(bbox_npz)
    bbox_xyxy = bbox['bbox_xyxy']
    bbox_xyxy_sq = bbox['bbox_xyxy_square']
    bbox_valid = bbox['bbox_valid']
    T = len(bbox_valid)

    vit = ViTPosePredictor(device=device, dtype=torch.float32)
    dino = DinoV3Encoder(device=device, dtype=torch.float32)

    kp_xy = np.zeros((T, N_KEYPOINTS, 2), dtype=np.float32)
    kp_sc = np.zeros((T, N_KEYPOINTS), dtype=np.float32)
    cls_feat = np.zeros((T, DINO_DIM), dtype=np.float16)

    reader = imageio.get_reader(str(mp4), 'ffmpeg')
    batch_imgs: list[np.ndarray] = []
    batch_boxes: list[np.ndarray] = []
    batch_crops: list[Image.Image] = []
    batch_idxs: list[int] = []

    def flush() -> None:
        if not batch_idxs: return
        kp_results = vit.batch(batch_imgs, batch_boxes)
        cls = dino.batch_cls(batch_crops).to(torch.float16).cpu().numpy()
        for i, idx in enumerate(batch_idxs):
            kp_xy[idx] = kp_results[i].xy[0]
            kp_sc[idx] = kp_results[i].scores[0]
            cls_feat[idx] = cls[i]
        batch_imgs.clear(); batch_boxes.clear(); batch_crops.clear(); batch_idxs.clear()

    log_every = 2000
    for i, frame in enumerate(reader):
        if i >= T:
            break
        if not bool(bbox_valid[i]):
            continue
        batch_imgs.append(frame)
        batch_boxes.append(bbox_xyxy[i:i+1])
        batch_crops.append(Image.fromarray(square_crop_padded(frame, bbox_xyxy_sq[i])))
        batch_idxs.append(i)
        if len(batch_idxs) >= INFER_BATCH:
            flush()
            if (i + 1) % log_every == 0:
                elapsed = time.time() - t0
                logger.info(f'{seq_name}[{device}]: {i+1}/{T} ({(i+1)/elapsed:.1f} fps)')
    flush()
    reader.close()

    atomic_write(targets['vitpose'], lambda f: np.savez_compressed(
        f, vitpose_kp=kp_xy, vitpose_scores=kp_sc))
    atomic_write(targets['dino'], lambda f: np.savez_compressed(
        f, dino_cls=cls_feat))
    logger.info(f'{seq_name}[{device}]: done in {time.time()-t0:.1f}s')
    return True


def _ready(seq: str) -> bool:
    out = OUT_ROOT / seq
    return (out / 'observer_full.mp4').exists() and (out / 'bbox.npz').exists()


def _done(seq: str) -> bool:
    out = OUT_ROOT / seq
    return (out / 'vitpose.npz').exists() and (out / 'dino_features.npz').exists()


def _worker(seq_chunk, gpu_id, force, cpu_threads, watch_interval):
    _apply_runtime_limits(cpu_threads)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    device = 'cuda:0'
    pending = list(seq_chunk)
    while pending:
        progress = False
        for s in list(pending):
            if not force and _done(s):
                pending.remove(s); progress = True; continue
            if not _ready(s):
                continue
            try:
                process_one(s, device=device, force=force)
                progress = True
            except Exception as e:
                logger.error(f'{s}[gpu{gpu_id}] FAILED: {e}')
                traceback.print_exc()
                progress = True
            pending.remove(s)
        if not pending:
            return
        if watch_interval > 0 and not progress:
            logger.info(f'gpu{gpu_id}: {len(pending)} seqs awaiting Phase A; sleeping {watch_interval}s')
            time.sleep(watch_interval)
        elif watch_interval == 0 and not progress:
            return


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--seqs', nargs='+')
    p.add_argument('--gpus', nargs='+', type=int, default=[0, 1, 2, 3])
    p.add_argument('--workers_per_gpu', type=int, default=2)
    p.add_argument('--cpu_threads_per_worker', type=int, default=4)
    p.add_argument('--force', action='store_true')
    p.add_argument('--watch_interval', type=int, default=0,
                   help='Seconds to sleep when waiting for Phase A mp4s. 0 = single pass.')
    args = p.parse_args()

    if args.seqs:
        seqs = args.seqs
    else:
        with open(SPLIT_JSON) as f:
            seqs = json.load(f)[SPLIT]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    n_workers = len(args.gpus) * args.workers_per_gpu
    if n_workers <= 1:
        _worker(seqs, args.gpus[0], args.force,
                args.cpu_threads_per_worker, args.watch_interval)
        return

    chunks: list[list[str]] = [[] for _ in range(n_workers)]
    for i, s in enumerate(seqs):
        chunks[i % n_workers].append(s)

    ctx = get_context('spawn')
    procs = []
    for w in range(n_workers):
        chunk = chunks[w]
        if not chunk: continue
        gpu_id = args.gpus[w % len(args.gpus)]
        proc = ctx.Process(target=_worker, args=(chunk, gpu_id, args.force,
                                                  args.cpu_threads_per_worker,
                                                  args.watch_interval))
        proc.start()
        procs.append(proc)
    for proc in procs:
        proc.join()


if __name__ == '__main__':
    main()
