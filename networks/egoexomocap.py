# --------------------------------------------
# EgoExoMoCap network: EgoNet + ego-exo fusion.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""EgoExoMoCap network: EgoNet produces a per-frame estimate that the ego-exo fusion
module refines with the observer cues. The two are sub-modules, so the network has a
single state_dict (`egonet.*`, `fusion.*`).

FK note: the fusion module consumes EgoNet's FK joint POSITIONS (keep_pos), and
SMPL-H forward kinematics needs a body model + betas — which live in the training model,
not the network. They are passed into forward() via the batch dict (`fk`, `body_model`,
`betas`); none is a parameter, so the checkpoint is unaffected.
"""
import torch
import torch.nn as nn

from networks.egonet import AvatarNet as _EgoNet
from networks.fusion import AvatarNet as _FusionNet


class AvatarNet(nn.Module):
    def __init__(self, egonet_arguments: dict,
                 keep_root_orient: bool = False,
                 keep_pose_body: bool = False,
                 keep_pos: bool = True,
                 **fusion_kwargs):
        super().__init__()
        self.egonet = _EgoNet(**egonet_arguments)
        self.fusion = _FusionNet(**fusion_kwargs)
        self.keep_root_orient = bool(keep_root_orient)
        self.keep_pose_body = bool(keep_pose_body)
        self.keep_pos = bool(keep_pos)

    def forward(self, batch: dict) -> dict:
        ego_out = self.egonet({'sparse_input': batch['sparse_input']})
        root = ego_out['root_orient']                                          # (B, T, 6)
        body = ego_out['pose_body']                                            # (B, T, 126)

        egonet_pos = None
        parts = []
        if self.keep_root_orient:
            parts.append(root)
        if self.keep_pose_body:
            parts.append(body)
        if self.keep_pos:
            egonet_pos = batch['fk'](
                body_model=batch['body_model'],
                global_orientation=root, joint_rotation=body,
                betas=batch.get('betas'),
            )                                                                  # (B, T, 22, 3)
            B, T = root.shape[:2]
            parts.append(egonet_pos.reshape(B, T, -1))                         # (B, T, 66)

        fusion_in = dict(batch)
        fusion_in['egonet_out'] = torch.cat(parts, dim=-1)
        out = dict(self.fusion(fusion_in))
        out['egonet_root'] = root
        out['egonet_body'] = body
        out['egonet_pos'] = egonet_pos
        return out
