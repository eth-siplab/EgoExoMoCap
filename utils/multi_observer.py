# --------------------------------------------
# Multi-observer test-time fusion (invoked via `main_test.py --multi_observer`).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Multi-observer fusion eval: when a wearer is seen by N>=2 observers at once, feed ALL N
exo tokens into the spatial transformer alongside the single ego token (the network already
handles a variable observer count), and read out the fused wearer pose. Reports the fused
MPJPE per scene and as a scene-macro over an optional protocol subset (a JSON of
{"scenes": {activity: [wearer ids] | null}}). No retraining. Called from main_test.py;
see that file for the CLI (`--multi_observer`).
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from utils.eval_metrics import mpjpe, REF_JOINT


def parse_pair(seq_name):
    """`.../<scene>_<subseq>__waria<w>_oaria<o>/...` -> (base, wearer id, observer id, name)."""
    parts = str(seq_name).split('/')
    name = parts[-2] if len(parts) >= 2 else parts[-1].replace('.pkl', '')
    if '__' not in name:
        return None
    base, pair = name.split('__', 1)
    try:
        w = pair.split('_o')[0].replace('waria', '')
        o = pair.split('_o')[1].replace('aria', '')
    except Exception:
        return None
    return base, w, o, name


def fuse_window(fnet, sparse, egonet_out, exo_list, dino_list, bbox_list, trust):
    """One window forward with N observer exo-tokens stacked at the spatial step; mirrors
    networks/egoexomocap.py FusionNet.forward for N tokens. `trust` (>0) drops an observer
    whose per-frame mean gating score is below it, keeping the best one if all fall below."""
    B, T, _ = sparse.shape
    D, K, kdim, N = fnet.embed_dim, fnet.num_keypoints, fnet.ray_kdim, len(exo_list)

    ego_tok = fnet.ego_token_embed(fnet._ego_features(sparse))
    if fnet.use_egonet:
        ego_tok = ego_tok + fnet.egonet_token_embed(egonet_out)

    exo_toks, scores_list = [], []
    for exo_rays, dino_cls, bbox_valid in zip(exo_list, dino_list, bbox_list):
        scores = fnet.scorenet(dino_cls)                                       # (B, T, K)
        rays = exo_rays.reshape(B, T, K, kdim)
        gated = (rays * scores.unsqueeze(-1)).reshape(B, T, K * kdim)
        exo_in = torch.cat([gated, bbox_valid.to(sparse.dtype).unsqueeze(-1)], dim=-1)
        exo_toks.append(fnet.exo_token_embed(exo_in))
        scores_list.append(scores.mean(dim=-1))                                # (B, T)

    M = 1 + N
    flat = torch.stack([ego_tok] + exo_toks, dim=2).reshape(B * T, M, D)       # (B*T, 1+N, D)

    kpm = None
    if trust > 0:
        ts = torch.stack(scores_list, dim=-1)                                  # (B, T, N)
        bad = ts < trust
        all_bad = bad.all(dim=-1, keepdim=True)
        if all_bad.any():
            keep = torch.zeros_like(bad).scatter_(-1, ts.argmax(dim=-1, keepdim=True), 1).bool()
            bad = torch.where(all_bad, ~keep, bad)
        ego_col = torch.zeros((B, T, 1), dtype=torch.bool, device=bad.device)
        kpm = torch.cat([ego_col, bad], dim=-1).reshape(B * T, M)

    fused = fnet.spatial_encoder(flat, src_key_padding_mask=kpm)[:, 0, :].reshape(B, T, D)
    out = fnet.temporal_encoder(fused + fnet.temporal_pe[:T].unsqueeze(0))
    return fnet.global_orientation_decoder(out), fnet.joint_rotation_decoder(out)


def run(opt, model, test_set, logger, protocol='', trust=0.65):
    """Multi-observer fusion eval over `test_set`, logging a per-scene single-vs-multi table
    and a scene-macro summary. `model` is already built and loaded by main_test.py."""
    device = model.device

    proto = None
    if protocol:
        pj = json.load(open(protocol))
        proto = {a: (None if wl is None else {w.replace('aria', '') for w in wl})
                 for a, wl in pj['scenes'].items()}

    bare = model.get_bare_model(model.net)
    bare.eval()
    fnet, enet = bare.fusion, bare.egonet
    ws = model.window_size
    fk, bm = model.fk, model.bm
    keep_ro, keep_pb, keep_pos = bare.keep_root_orient, bare.keep_pose_body, bare.keep_pos

    groups = defaultdict(list)
    for i, entry in enumerate(test_set.cache):
        p = parse_pair(entry['seq_name'])
        if p is not None:
            groups[(p[0], p[1])].append(i)
    groups = {k: v for k, v in groups.items() if len(v) >= 2}   # only wearers seen by >=2 observers

    def joints(root6d, body6d, betas, n):
        return fk(body_model=bm, global_orientation=root6d.unsqueeze(0),
                  joint_rotation=body6d.unsqueeze(0),
                  betas=betas[:, :n] if betas is not None else None).squeeze(0)

    def error(pred, gt):                                        # aligned to the reference joint
        r = REF_JOINT
        pred = pred - pred[:, r:r + 1] + gt[:, r:r + 1]
        return (mpjpe(pred, gt) * 100).item()

    per_scene = defaultdict(list)
    for (base, w), idxs in groups.items():
        scene, activity = '_'.join(base.split('_')[:2]), base.split('_')[1]
        if proto is not None:
            if activity not in proto:
                continue
            if proto[activity] is not None and w not in proto[activity]:
                continue

        batches = [{k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in default_collate([test_set[i]]).items()} for i in sorted(idxs)]
        model.feed_data(batches[0])
        sparse_full, betas_full = model.sparse.squeeze(0), model.GT_betas
        n_chunks = sparse_full.shape[0] // ws
        if n_chunks == 0:
            continue
        n = n_chunks * ws
        exo = [b['exo_rays'].squeeze(0) for b in batches]
        dino = [b['dino_cls'].squeeze(0) for b in batches]
        bbox = [b['bbox_valid'].squeeze(0) for b in batches]

        Rm, Bm = [], []
        with torch.no_grad():
            for c in range(n_chunks):
                s, e = c * ws, (c + 1) * ws
                sp = sparse_full[s:e].unsqueeze(0)
                bc = betas_full[:, s:e] if betas_full is not None else None
                eo = enet({'sparse_input': sp})
                parts = []
                if keep_ro: parts.append(eo['root_orient'])
                if keep_pb: parts.append(eo['pose_body'])
                if keep_pos:
                    parts.append(fk(body_model=bm, global_orientation=eo['root_orient'],
                                    joint_rotation=eo['pose_body'], betas=bc).reshape(1, e - s, -1))
                ego_out = torch.cat(parts, dim=-1)
                exs = [x[s:e].unsqueeze(0) for x in exo]
                dis = [x[s:e].unsqueeze(0) for x in dino]
                bbs = [x[s:e].unsqueeze(0) for x in bbox]
                rm, bmm = fuse_window(fnet, sp, ego_out, exs, dis, bbs, trust)
                Rm.append(rm.squeeze(0)); Bm.append(bmm.squeeze(0))

        gt_j = joints(model.GT_global_orientation.squeeze(0)[:n],
                      model.GT_joint_rotation.squeeze(0)[:n], betas_full, n)
        per_scene[scene].append(error(joints(torch.cat(Rm), torch.cat(Bm), betas_full, n), gt_j))

    logger.info(f'{"scene":<15}{"groups":>7}{"MPJPE":>9}')
    for sc in sorted(per_scene):
        logger.info(f'{sc:<15}{len(per_scene[sc]):>7}{np.mean(per_scene[sc]):>9.3f}')
    scenes = sorted(per_scene)
    macro = np.mean([np.mean(per_scene[sc]) for sc in scenes])
    logger.info(f'scene-macro MPJPE over {scenes}:  {macro:.3f} cm')
