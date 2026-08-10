# --------------------------------------------
# Rerun ViTPose/DINO on EgoNet bboxes.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Phase 2: For each test seq, read precomputed observer_full.mp4, crop with
the EgoNet-derived bbox (saved by Phase 1), run ViTPose + DINO.

Saves vitpose_egonet.npz (vitpose_kp + vitpose_scores) and
dino_features_egonet.npz (dino_cls).

Use the pymeria env (has cv2, transformers, dinov3 etc).

Usage:
    pymeria-python rerun_vitpose_dino_egonet_bbox.py --gpu 0
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from vitpose_predictor import ViTPosePredictor  # noqa: E402
from dinov3_encoder import DinoV3Encoder        # noqa: E402

PINHOLE_W = PINHOLE_H = 1408
INFER_BATCH = 32


def crop_square(img: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = bbox.astype(int)
    S = int(round(max(x1 - x0, y1 - y0)))
    if S <= 0:
        return np.zeros((1, 1, 3), dtype=img.dtype)
    out = np.zeros((S, S, 3), dtype=img.dtype)
    H, W = img.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(W, x1), min(H, y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return out
    sx1 = sx0 + (ix1 - ix0); sy1 = sy0 + (iy1 - iy0)
    out[sy0:sy1, sx0:sx1] = img[iy0:iy1, ix0:ix1]
    return out


def process_seq(seq_dir: Path, vp: ViTPosePredictor, de: DinoV3Encoder, force: bool = False,
                suffix: str = '_egonet'):
    # suffix selects the bbox feature set (default '_egonet').
    bbox_npz = seq_dir / f'bbox{suffix}.npz'
    video_mp4 = seq_dir / 'observer_full.mp4'
    out_vp = seq_dir / f'vitpose{suffix}.npz'
    out_dino = seq_dir / f'dino_features{suffix}.npz'

    if not bbox_npz.exists():
        print(f'  skip: missing bbox{suffix}.npz')
        return False
    if not video_mp4.exists():
        print(f'  skip: missing observer_full.mp4')
        return False
    if out_vp.exists() and out_dino.exists() and not force:
        print(f'  skip: already done')
        return True

    bb = np.load(bbox_npz)
    rect = bb['bbox_xyxy']           # (T, 4)
    sq = bb['bbox_xyxy_square']      # (T, 4)
    valid = bb['bbox_valid']         # (T,)
    T = rect.shape[0]

    cap = cv2.VideoCapture(str(video_mp4))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_video < T:
        print(f'  warning: video has {n_video} frames, bbox has {T}; truncating to {n_video}')
        T = n_video

    vit_kp = np.zeros((T, 13, 2), dtype=np.float32)
    vit_sc = np.zeros((T, 13), dtype=np.float32)
    dino_cls = np.zeros((T, 768), dtype=np.float16)

    t0 = time.time()
    n_done = 0
    for batch_start in range(0, T, INFER_BATCH):
        batch_end = min(batch_start + INFER_BATCH, T)
        # Read frames sequentially via cap
        crops_rect = []
        offsets_rect = []
        crops_sq = []
        idx_in_batch = []
        for i in range(batch_start, batch_end):
            ok, frame = cap.read()
            if not ok:
                continue
            # cv2 reads BGR; convert to RGB for ViTPose/DINO consistency
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if not bool(valid[i]):
                continue
            r = rect[i].astype(int)
            rx0, ry0, rx1, ry1 = max(0, r[0]), max(0, r[1]), min(PINHOLE_W, r[2]), min(PINHOLE_H, r[3])
            if rx1 <= rx0 + 1 or ry1 <= ry0 + 1:
                continue
            rect_crop = frame_rgb[ry0:ry1, rx0:rx1].copy()
            sq_crop = crop_square(frame_rgb, sq[i])
            crops_rect.append(rect_crop)
            offsets_rect.append((float(rx0), float(ry0)))
            crops_sq.append(sq_crop)
            idx_in_batch.append(i)

        if crops_rect:
            vp_boxes = [np.array([[0, 0, im.shape[1], im.shape[0]]], dtype=np.float32) for im in crops_rect]
            kp_list = vp.batch(crops_rect, vp_boxes)
            cls_batch = de.batch_cls(crops_sq).cpu().numpy().astype(np.float16)
            for fi, kp, off, cls in zip(idx_in_batch, kp_list, offsets_rect, cls_batch):
                vit_kp[fi] = kp.xy[0] + np.array(off, dtype=np.float32)
                vit_sc[fi] = kp.scores[0]
                dino_cls[fi] = cls
            n_done += len(crops_rect)

        if batch_start % (INFER_BATCH * 10) == 0:
            elapsed = time.time() - t0
            print(f'    {batch_end}/{T} ({batch_end/elapsed:.1f} fps)')

    cap.release()

    np.savez_compressed(out_vp, vitpose_kp=vit_kp, vitpose_scores=vit_sc)
    np.savez_compressed(out_dino, dino_cls=dino_cls)
    elapsed = time.time() - t0
    print(f'  done: {n_done}/{T} valid in {elapsed:.0f}s ({T/elapsed:.1f} fps)')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_root', default='dataset/nymeria_extracted/test')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--seq_filter', default='', help='only process seqs containing this substring')
    ap.add_argument('--shard', type=int, default=0, help='which shard (0-indexed) of num_shards to process')
    ap.add_argument('--num_shards', type=int, default=1, help='split seqs into this many shards for parallel runs')
    ap.add_argument('--bbox_suffix', default='_egonet', help="bbox feature suffix (default '_egonet')")
    args = ap.parse_args()

    import os as _os
    _os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = 'cuda'

    print('Loading ViTPose...')
    vp = ViTPosePredictor(device=device)
    print('Loading DINO...')
    de = DinoV3Encoder(device=device)

    test_root = Path(args.test_root)
    seqs = sorted([p for p in test_root.iterdir() if p.is_dir()])
    if args.seq_filter:
        seqs = [s for s in seqs if args.seq_filter in s.name]
    if args.num_shards > 1:
        seqs = [s for i, s in enumerate(seqs) if i % args.num_shards == args.shard]
        print(f'Sharded: shard {args.shard}/{args.num_shards}, {len(seqs)} seqs')
    print(f'Processing {len(seqs)} seqs')
    for i, seq_dir in enumerate(seqs):
        print(f'[{i+1}/{len(seqs)}] {seq_dir.name}')
        try:
            process_seq(seq_dir, vp, de, force=args.force, suffix=args.bbox_suffix)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'  FAILED: {e}')


if __name__ == '__main__':
    main()
