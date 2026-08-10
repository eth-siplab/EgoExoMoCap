# --------------------------------------------
# Evaluation metrics: MPJPE / MPJVE / jitter.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Per-sequence pose-evaluation metrics, shared by main_test.py and main_train.py.

Position inputs are (T, J, 3) in metres for a single sequence. `sequence_metrics` returns a
dict of 0-d tensors in base units (m, m/s, m/s^3); the caller scales for display (x100 -> cm,
x1e-2 -> 1e2 m/s^3). Averaging across sequences is a plain mean of these per-sequence dicts.
"""
import torch

REF_JOINT = 15
# 22-joint SMPL-H body split (13 upper : 9 lower). Upper: 3,6,9,12,13,14,15,16,17,18,19,20,21.
# Lower: 0,1,2,4,5,7,8,10,11.
UPPER_JOINTS = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
LOWER_JOINTS = [0, 1, 2, 4, 5, 7, 8, 10, 11]


def mpjpe(pred, gt, joints=None):
    """Mean per-joint Euclidean error over (T, J, 3); optionally on a joint subset."""
    if joints is not None:
        pred, gt = pred[:, joints], gt[:, joints]
    return torch.sqrt(torch.sum(torch.square(pred - gt), dim=-1)).mean()


def velocity(pos, fps):
    """Finite-difference velocity (T-1, J, 3) in m/s."""
    return (pos[1:] - pos[:-1]) * fps


def jitter(pos, fps):
    """Mean jerk (3rd-derivative) magnitude of `pos` in m/s^3; 0 for sequences of <=3 frames."""
    if pos.shape[0] <= 3:
        return torch.tensor(0., device=pos.device)
    jerk = (pos[3:] - 3 * pos[2:-1] + 3 * pos[1:-2] - pos[:-3]) * (fps ** 3)
    return torch.sqrt(torch.sum(torch.square(jerk), dim=-1)).mean()


def sequence_metrics(pred_pos, gt_pos, fps):
    """All per-sequence metrics as 0-d tensors (base units)."""
    r = REF_JOINT
    pred = pred_pos + (gt_pos[:, r:r + 1] - pred_pos[:, r:r + 1])
    return {
        'mpjpe':       mpjpe(pred, gt_pos),
        'mpjpe_upper': mpjpe(pred, gt_pos, UPPER_JOINTS),
        'mpjpe_lower': mpjpe(pred, gt_pos, LOWER_JOINTS),
        'mpjve':       mpjpe(velocity(pred, fps), velocity(gt_pos, fps)),
        'jitter':      jitter(pred, fps),
    }


def mean_metrics(rows):
    """Mean of a list of per-sequence metric dicts (all sharing the same keys)."""
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
