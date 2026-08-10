# --------------------------------------------
# Ego-exo fusion model for full-body pose.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""EgoExoMoCap model.

Extends ModelEgoPoserSeq2seq with the exo branch: alongside the wearer's sparse
tracking signal, the network takes observer cues (exo_rays, dino_cls, bbox_valid)
and predicts the full-body pose. An auxiliary loss on EgoNet's own per-frame output
(weight `egonet_aux_weight`) keeps EgoNet independently usable. The whole network
trains, saves, and loads as a single checkpoint.
"""
import os

import numpy as np
import torch
from torch.optim import Adam

from models.model_egoposer_seq2seq import ModelEgoPoserSeq2seq
from utils import utils_transform


class ModelEgoExoMoCap(ModelEgoPoserSeq2seq):

    def __init__(self, opt):
        super().__init__(opt)
        self.egonet_aux_weight = float(opt.get('egonet_aux_weight', 0.0))
        self._aux = self.egonet_aux_weight > 0.0
        # define_net() applied init_weights to the whole network; restore EgoNet's own
        # default init by re-instantiating that sub-module. Runs before init_train()
        # -> define_optimizer(), so the fresh params are picked up by the optimizer.
        from networks.egoexomocap import EgoNet as _EgoNet
        ego_args = opt['net']['network_arguments']['egonet_arguments']
        self.get_bare_model(self.net).egonet = _EgoNet(**ego_args).to(self.device)

    def define_optimizer(self):
        optim_params = [v for v in self.net.parameters() if v.requires_grad]
        self.optimizer = Adam(optim_params, lr=self.opt_train['optimizer_lr'], weight_decay=0)

    def load(self, test=False):
        # Name-based partial load: keys present in the checkpoint are copied by name, and
        # any parameter absent from it keeps its initialization. This is needed when
        # loading a checkpoint whose parameter set differs slightly from the current net;
        # the base-class positional (zip) load would silently misalign in that case.
        load_path_net = self.opt['path']['pretrained_net'] if not test else self.opt['path']['pretrained']
        if not load_path_net:
            return
        sd_old = torch.load(load_path_net, map_location='cpu')
        if isinstance(sd_old, dict) and 'params' in sd_old:
            sd_old = sd_old['params']
        sd_old = {k.replace('module.', '', 1) if k.startswith('module.') else k: v
                  for k, v in sd_old.items()}
        net = self.get_bare_model(self.net)
        sd_new = net.state_dict()
        n_loaded, n_skipped_shape, n_skipped_missing = 0, 0, 0
        for k, v in sd_old.items():
            if k in sd_new:
                if sd_new[k].shape == v.shape:
                    sd_new[k] = v
                    n_loaded += 1
                else:
                    n_skipped_shape += 1
                    print(f'  shape mismatch on {k}: ckpt {tuple(v.shape)} vs net {tuple(sd_new[k].shape)} — skipped')
            else:
                n_skipped_missing += 1
        net.load_state_dict(sd_new, strict=True)
        new_keys = set(sd_new) - set(sd_old)
        print(f'[ModelEgoExoMoCap] partial-load: {n_loaded} loaded, '
              f'{n_skipped_shape} shape-skipped, {n_skipped_missing} ckpt-only-skipped, '
              f'{len(new_keys)} new-init-kept')
        if new_keys:
            print(f'  new-init kept: {sorted(new_keys)[:5]}{"..." if len(new_keys) > 5 else ""}')

    def feed_data(self, data):
        super().feed_data(data)
        self.exo_rays = data['exo_rays'].to(self.device)
        self.dino_cls = data['dino_cls'].to(self.device)
        self.bbox_valid = data['bbox_valid'].to(self.device)

    def net_forward(self):
        net = self.get_bare_model(self.net)
        x = {
            'sparse_input': self.sparse,
            'exo_rays': self.exo_rays,
            'dino_cls': self.dino_cls,
            'bbox_valid': self.bbox_valid,
            'fk': self.fk, 'body_model': self.bm, 'betas': self.GT_betas,
        }
        out = net(x)
        self.E_global_orientation = out['root_orient']
        self.E_joint_rotation = out['pose_body']
        self.E_betas = out.get('betas')
        self.E_egonet_root = out['egonet_root']
        self.E_egonet_body = out['egonet_body']
        self.E_egonet_position = out['egonet_pos']
        betas_for_pred = self.E_betas if self.E_betas is not None else self.GT_betas
        self.E_joint_position = self.fk(
            body_model=self.bm,
            global_orientation=self.E_global_orientation,
            joint_rotation=self.E_joint_rotation,
            betas=betas_for_pred,
        )

    def optimize_parameters(self, current_step):
        self.optimizer.zero_grad()
        self.net_forward()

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

        aux_rot_loss = torch.tensor(0., device=self.device)
        aux_orient_loss = torch.tensor(0., device=self.device)
        aux_pos_loss = torch.tensor(0., device=self.device)
        if self._aux:
            aux_rot_loss = self.lossfn(self.E_egonet_body, self.GT_joint_rotation)
            aux_orient_loss = self.lossfn(self.E_egonet_root, self.GT_global_orientation)
            aux_pos_loss = self.lossfn(self.E_egonet_position, self.GT_joint_position)
            loss = loss + self.egonet_aux_weight * (
                self.global_orientation_weight * aux_orient_loss +
                self.joint_rotation_weight * aux_rot_loss +
                self.joint_position_weight * aux_pos_loss
            )

        loss.backward()
        self.optimizer.step()

        optimizer_clipgrad = self.opt_train['optimizer_clipgrad'] if self.opt_train['optimizer_clipgrad'] else 0
        if optimizer_clipgrad > 0:
            torch.nn.utils.clip_grad_norm_(
                self.get_bare_model(self.net).parameters(),
                max_norm=self.opt_train['optimizer_clipgrad'], norm_type=2,
            )

        self.log_dict['total_loss'] = loss.item()
        self.log_dict['global_orientation_loss'] = global_orientation_loss.item()
        self.log_dict['joint_rotation_loss'] = joint_rotation_loss.item()
        self.log_dict['joint_position_loss'] = joint_position_loss.item()
        self.log_dict['shape_loss'] = shape_loss.item()
        if self._aux:
            self.log_dict['egonet_rot_loss'] = aux_rot_loss.item()
            self.log_dict['egonet_orient_loss'] = aux_orient_loss.item()
            self.log_dict['egonet_pos_loss'] = aux_pos_loss.item()

    def test(self):
        net = self.get_bare_model(self.net)
        net.eval()
        sparse = self.sparse.squeeze()
        head_T_full = self.head_trans4x4_global.squeeze()
        ws = self.window_size
        exo_rays = self.exo_rays.squeeze(0)
        dino_cls = self.dino_cls.squeeze(0)
        bbox_valid = self.bbox_valid.squeeze(0)

        test_stride = int(os.environ.get('TEST_STRIDE', '0'))

        def _run_window(s: int, e: int):
            x = {
                'sparse_input': sparse[s:e].unsqueeze(0),
                'exo_rays': exo_rays[s:e].unsqueeze(0),
                'dino_cls': dino_cls[s:e].unsqueeze(0),
                'bbox_valid': bbox_valid[s:e].unsqueeze(0),
                'fk': self.fk, 'body_model': self.bm,
                'betas': self.GT_betas[:, s:e] if self.GT_betas is not None else None,
            }
            out = net(x)
            return out['root_orient'].squeeze(0), out['pose_body'].squeeze(0)

        with torch.no_grad():
            T = sparse.shape[0]
            use_sliding = 0 < test_stride < ws

            if not use_sliding:
                n_chunks = T // ws
                n_frames = n_chunks * ws
                self.eval_n_frames = n_frames
                preds_root, preds_body = [], []
                for i in range(n_chunks):
                    rp, bp = _run_window(i * ws, (i + 1) * ws)
                    preds_root.append(rp)
                    preds_body.append(bp)
                E_root = torch.cat(preds_root, dim=0)
                E_body = torch.cat(preds_body, dim=0)
            else:
                overlap = ws - test_stride
                w_np = np.minimum(
                    overlap,
                    np.minimum(np.arange(1, ws + 1), np.arange(1, ws + 1)[::-1]),
                ).astype(np.float32) / float(overlap)
                weight = torch.from_numpy(w_np).to(self.device)
                T_eff = ((T - ws) // test_stride) * test_stride + ws if T >= ws else 0
                self.eval_n_frames = T_eff
                starts = list(range(0, T_eff - ws + 1, test_stride))
                accum_root = torch.zeros((T_eff, 6), device=self.device, dtype=torch.float32)
                accum_body = torch.zeros((T_eff, 126), device=self.device, dtype=torch.float32)
                accum_w = torch.zeros((T_eff,), device=self.device, dtype=torch.float32)
                for s_t in starts:
                    e_t = s_t + ws
                    rp, bp = _run_window(s_t, e_t)
                    accum_root[s_t:e_t] += rp.float() * weight[:, None]
                    accum_body[s_t:e_t] += bp.float() * weight[:, None]
                    accum_w[s_t:e_t] += weight
                accum_w = accum_w.clamp_min(1e-6)
                E_root = (accum_root / accum_w[:, None]).to(sparse.dtype)
                E_body = (accum_body / accum_w[:, None]).to(sparse.dtype)
                n_frames = T_eff

        self.E = torch.cat([E_root, E_body], dim=-1).to(self.device)
        predicted_angle = utils_transform.sixd2aa(
            self.E.reshape(-1, 6).detach()
        ).reshape(self.E.shape[0], -1).float()

        t_head2world = head_T_full[:, :3, 3][:n_frames]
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

        joints_local = _chunked_bm_jtr(predicted_angle[..., 3:66], predicted_angle[..., :3], betas=betas_test)
        t_head2root = joints_local[:, 15, :]
        t_root2world = -t_head2root + t_head2world
        self.predicted_translation = t_root2world

        self.predicted_position = _chunked_bm_jtr(
            predicted_angle[..., 3:66], predicted_angle[..., :3],
            trans=self.predicted_translation, betas=betas_test,
        )
        self.predicted_body = None
        self.predicted_angle = predicted_angle

        net.train()
