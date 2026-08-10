# --------------------------------------------
# Seq2seq model wrapper (base for the fusion models).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""EgoPoser seq2seq variant — model wrapper.

Differences from model_egoposer.ModelEgoPoser:
    1. optimize_parameters: loss against the FULL window (B, T, ...), not just frame [-1].
    2. test: non-overlapping window inference. Each forward pass predicts T frames;
       chunks are concatenated. Last partial chunk (< window_size frames) is dropped.
    3. current_gt: aligned with non-overlapping eval (uses [:n_aligned] instead of
       [init_frame:]).

Inherits everything else (model build, FK, body model, save/load) from the base class.
"""
from collections import OrderedDict

import torch

from models.model_egoposer import ModelEgoPoser
from utils import utils_transform


class ModelEgoPoserSeq2seq(ModelEgoPoser):

    def net_forward(self):
        """Override: keep full-window betas (B,T,16) so FK matches per-timestep predictions."""
        x = {'sparse_input': self.sparse}
        output = self.net(x)
        self.E_global_orientation = output['root_orient']    # (B, T, 6)
        self.E_joint_rotation = output['pose_body']          # (B, T, 126)
        self.E_betas = output.get('betas')
        if self.E_betas is not None:
            betas_for_pred = self.E_betas
        else:
            betas_for_pred = self.GT_betas                   # (B, T, 16) — don't slice
        self.E_joint_position = self.fk(
            body_model=self.bm,
            global_orientation=self.E_global_orientation,
            joint_rotation=self.E_joint_rotation,
            betas=betas_for_pred,
        )

    def optimize_parameters(self, current_step):
        self.optimizer.zero_grad()
        self.net_forward()

        # Full-window losses (E_* now have shape (B, T, ...) instead of (B, ...))
        joint_rotation_loss = self.lossfn(self.E_joint_rotation, self.GT_joint_rotation)
        global_orientation_loss = self.lossfn(self.E_global_orientation, self.GT_global_orientation)
        joint_position_loss = self.lossfn(self.E_joint_position, self.GT_joint_position)
        if self.E_betas is not None:
            shape_regularization = self.lossfn(self.E_betas, torch.zeros_like(self.E_betas))
            shape_loss = self.lossfn(self.E_betas, self.GT_betas)
        else:
            shape_regularization = torch.tensor(0.).to(self.device)
            shape_loss = torch.tensor(0.).to(self.device)

        loss = (self.global_orientation_weight * global_orientation_loss +
                self.joint_rotation_weight * joint_rotation_loss +
                self.joint_position_weight * joint_position_loss +
                self.shape_weight * shape_regularization)

        loss.backward()
        self.optimizer.step()

        optimizer_clipgrad = self.opt_train['optimizer_clipgrad'] if self.opt_train['optimizer_clipgrad'] else 0
        if optimizer_clipgrad > 0:
            torch.nn.utils.clip_grad_norm_(
                self.net.module.parameters(),
                max_norm=self.opt_train['optimizer_clipgrad'], norm_type=2,
            )

        self.log_dict['total_loss'] = loss.item()
        self.log_dict['global_orientation_loss'] = global_orientation_loss.item()
        self.log_dict['joint_rotation_loss'] = joint_rotation_loss.item()
        self.log_dict['joint_position_loss'] = joint_position_loss.item()
        self.log_dict['shape_loss'] = shape_loss.item()

    def test(self):
        """Non-overlapping window inference: each chunk -> one forward, predicts T frames."""
        self.net.eval()
        self.sparse = self.sparse.squeeze()                      # (T, 54)
        self.head_trans4x4_global = self.head_trans4x4_global.squeeze()  # (T, 4, 4)
        ws = self.window_size

        with torch.no_grad():
            T = self.sparse.shape[0]
            n_chunks = T // ws
            n_frames = n_chunks * ws
            self.eval_n_frames = n_frames                        # consumed by current_gt

            preds_root, preds_body = [], []
            for i in range(n_chunks):
                s, e = i * ws, (i + 1) * ws
                x = {
                    'sparse_input': self.sparse[s:e].unsqueeze(0),     # (1, ws, 54)
                }
                out = self.net(x)
                preds_root.append(out['root_orient'].squeeze(0))       # (ws, 6)
                preds_body.append(out['pose_body'].squeeze(0))         # (ws, 126)

            E_root = torch.cat(preds_root, dim=0)                      # (n_frames, 6)
            E_body = torch.cat(preds_body, dim=0)                      # (n_frames, 126)

        self.E = torch.cat([E_root, E_body], dim=-1).to(self.device)   # (n_frames, 132)
        predicted_angle = utils_transform.sixd2aa(
            self.E.reshape(-1, 6).detach()
        ).reshape(self.E.shape[0], -1).float()                         # (n_frames, 66) axis-angle

        # FK to recover root translation (head joint -> world).
        # Use GT betas so predicted FK is in the same body shape as GT FK.
        # Both bm() calls are chunked to avoid OOM on long Nymeria val seqs (~22k frames),
        # especially under GPU memory contention.
        t_head2world = self.head_trans4x4_global[:, :3, 3][:n_frames]
        betas_test = self.GT_betas.squeeze()[:n_frames].reshape(-1, 16).float() if self.GT_betas is not None else None

        def _chunked_bm_jtr(pose_body, root_orient, trans=None, betas=None, chunk=4096):
            N = pose_body.shape[0]
            if N <= chunk:
                kw = {'pose_body': pose_body, 'root_orient': root_orient}
                if trans is not None: kw['trans'] = trans
                if betas is not None: kw['betas'] = betas
                return self.bm(**kw).Jtr[:, :22, :]
            out = []
            for s in range(0, N, chunk):
                e = min(s + chunk, N)
                kw = {'pose_body': pose_body[s:e], 'root_orient': root_orient[s:e]}
                if trans is not None: kw['trans'] = trans[s:e]
                if betas is not None: kw['betas'] = betas[s:e]
                out.append(self.bm(**kw).Jtr[:, :22, :])
            return torch.cat(out, dim=0)

        # Pass 1: canonical body (no trans) to read joint 15 in head-local frame
        joints_local = _chunked_bm_jtr(predicted_angle[..., 3:66], predicted_angle[..., :3], betas=betas_test)
        t_head2root = joints_local[:, 15, :]
        t_root2world = -t_head2root + t_head2world
        self.predicted_translation = t_root2world

        # Pass 2: with trans → world-frame joint positions
        self.predicted_position = _chunked_bm_jtr(
            predicted_angle[..., 3:66], predicted_angle[..., :3],
            trans=self.predicted_translation, betas=betas_test,
        )
        self.predicted_body = None  # not consumed downstream; saved for API compat
        self.predicted_angle = predicted_angle

        self.net.train()

    def current_gt(self):
        """GT aligned to non-overlapping prediction range (frames [0, n_frames))."""
        n = self.eval_n_frames
        num_frames = self.GT_joint_rotation.squeeze().shape[0]
        body_parms = OrderedDict()
        body_parms['pose_body'] = utils_transform.sixd2aa(
            self.GT_joint_rotation.squeeze().reshape(num_frames, -1, 6), batch=True
        ).reshape(num_frames, -1)[:n]
        body_parms['root_orient'] = utils_transform.sixd2aa(
            self.GT_global_orientation.squeeze()
        )[:n]
        body_parms['trans'] = self.GT_pos_root.squeeze()[:n]
        joint_position = self.GT_joint_position + self.GT_pos_root.squeeze().unsqueeze(1)
        joint_position[..., :2] += self.offset
        body_parms['position'] = joint_position[:n]
        # body_parms['body'] not consumed downstream — skip to avoid OOM on long seqs.
        body_parms['body'] = None
        return body_parms
