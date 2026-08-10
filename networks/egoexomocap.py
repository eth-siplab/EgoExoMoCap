# --------------------------------------------
# EgoExoMoCap network (EgoNet + ego-exo fusion, all in one file).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""EgoExoMoCap network. Three pieces in one file:

    EgoNet     — ego-only coarse per-frame pose from the wearer's sparse head/wrist
                 signal (MLP-Mixer encoder).
    FusionNet  — fuses the wearer's ego token with observer (exo) tokens: a DINO ScoreNet
                 gates the unprojected keypoint rays, a Spatial Transformer fuses
                 [ego, exo_1..N] per frame, a Temporal Transformer smooths over time.
    AvatarNet  — the top-level network (what `network_name: egoexomocap` selects): runs
                 EgoNet, feeds its coarse pose into FusionNet, and reads out the refined
                 full-body pose. EgoNet and FusionNet are sub-modules, so the whole network
                 is a single state_dict (`egonet.*`, `fusion.*`).

FK note: FusionNet consumes EgoNet's FK joint POSITIONS (keep_pos), and SMPL-H forward
kinematics needs a body model + betas — which live in the training model, not the network.
They are passed into forward() via the batch dict (`fk`, `body_model`, `betas`); none is a
parameter, so the checkpoint is unaffected.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


# ==============================================================================
# EgoNet: ego-only coarse-pose network (MLP-Mixer)
# ==============================================================================
class MLPMixerBlock(nn.Module):
    """One MLP-Mixer block: token mixing + channel mixing, both with residual + LN."""
    def __init__(self, num_tokens, embed_dim, ff_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, num_tokens),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):  # (B, T, E)
        # Token mixing: transpose to (B, E, T), MLP over T, transpose back
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        # Channel mixing: per-token MLP over E
        x = x + self.channel_mlp(self.norm2(x))
        return x


class EgoNet(nn.Module):
    """Ego-only coarse-pose network (seq2seq, MLP-Mixer encoder): takes the wearer's
    sparse head/wrist signal and predicts per-frame SMPL-H pose. In EgoExoMoCap it is a
    sub-module of AvatarNet, trained jointly, and its output feeds FusionNet."""
    def __init__(self, input_dim, num_layer, embed_dim, nhead, window_size,
                 spatial_normalization=True, shape_estimation=False, ff_dim=2048,
                 pe_type='sinusoidal', num_input=3):
        super().__init__()
        # `nhead` kept in signature only for yaml compatibility; unused here.
        del nhead
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.spatial_normalization = spatial_normalization
        self.pe_type = pe_type
        self.num_input = int(num_input)
        if self.num_input not in (1, 3):
            raise ValueError(f'num_input must be 1 or 3, got {num_input}')

        self.linear_embedding = nn.Linear(input_dim, embed_dim)

        if pe_type == 'sinusoidal':
            pe = torch.zeros(window_size, embed_dim)
            pos = torch.arange(0, window_size, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32)
                            * -(math.log(10000.0) / embed_dim))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer('pos_encoding', pe)  # (T, E)
        elif pe_type == 'learned':
            self.pos_encoding = nn.Parameter(torch.empty(window_size, embed_dim))
            nn.init.normal_(self.pos_encoding, std=0.02)
        else:
            raise ValueError(f"pe_type must be 'sinusoidal' or 'learned'; got {pe_type!r}")

        # MLP-Mixer encoder: stacked token-mixing + channel-mixing blocks.
        # token_ff_dim defaults to ff_dim (kept at channel_mlp's width).
        self.encoder = nn.ModuleList([
            MLPMixerBlock(num_tokens=window_size, embed_dim=embed_dim, ff_dim=ff_dim)
            for _ in range(num_layer)
        ])

        self.global_orientation_decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 6)
        )
        self.joint_rotation_decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 126)
        )
        self.shape_decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 16)
        ) if shape_estimation else None

    def forward(self, x):
        input_tensor = x['sparse_input']  # (B, T, 54) or (B, T, 18) for num_input=1

        if self.num_input == 1:
            # 1pt layout: [0:6] head rot6d, [6:12] head rot_vel, [12:15] head pos, [15:18] head pos_vel
            if self.spatial_normalization:
                head_horizontal_trans = input_tensor.clone()[..., 12:14].detach()
                input_tensor[..., 12:14] -= head_horizontal_trans
            delta_0 = input_tensor[..., 12:14] - input_tensor[..., [0], 12:14]
            input_tensor = torch.cat([input_tensor, delta_0], dim=-1)  # (B, T, 20)
            # no hand masking for head-only input
        else:
            if self.spatial_normalization:
                head_horizontal_trans = input_tensor.clone()[..., 36:38].detach()
                input_tensor[..., 36:38] -= head_horizontal_trans
                input_tensor[..., 39:41] -= head_horizontal_trans
                input_tensor[..., 42:44] -= head_horizontal_trans

            delta_0 = input_tensor[..., 36:38] - input_tensor[..., [0], 36:38]
            delta_1 = input_tensor[..., 39:41] - input_tensor[..., [0], 39:41]
            delta_2 = input_tensor[..., 42:44] - input_tensor[..., [0], 42:44]
            input_tensor = torch.cat([input_tensor, delta_0, delta_1, delta_2], dim=-1)  # (B, T, 60)

        h = self.linear_embedding(input_tensor)            # (B, T, E)
        T = h.shape[1]
        h = h + self.pos_encoding[:T].unsqueeze(0)         # add temporal PE

        for block in self.encoder:
            h = block(h)                                    # (B, T, E) -> (B, T, E)

        root_orient = self.global_orientation_decoder(h)   # (B, T, 6)
        pose_body = self.joint_rotation_decoder(h)         # (B, T, 126)
        betas = self.shape_decoder(h) if self.shape_decoder is not None else None
        return {'root_orient': root_orient, 'pose_body': pose_body, 'betas': betas}


# ==============================================================================
# FusionNet: ego-exo fusion module (DINO ScoreNet + spatial/temporal transformers)
# ==============================================================================
def _sinusoidal_pe(window_size: int, embed_dim: int) -> torch.Tensor:
    pe = torch.zeros(window_size, embed_dim)
    pos = torch.arange(0, window_size, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32)
                    * -(math.log(10000.0) / embed_dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class ScoreNet(nn.Module):
    """DINO CLS (768) -> K per-keypoint sigmoid weights via two-layer MLP (768 -> 512 -> K)."""
    def __init__(self, in_dim: int = 768, hidden: int = 512, k: int = 13):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, k),
        )

    def forward(self, dino_cls: torch.Tensor) -> torch.Tensor:  # (B, T, 768) -> (B, T, K)
        return torch.sigmoid(self.mlp(dino_cls))


class FusionNet(nn.Module):
    """Ego-exo fusion module: fuses the wearer's ego token with observer (exo) tokens.

    Args (matches yaml `network_arguments`):
        input_dim_ego        ego signal dim (54 sparse + 6 deltas = 60 by convention; we add the
                             6-d delta inside, so pass 54 here)
        egonet_out_dim       coarse pose dim from EgoNet (default 132 = 6 root + 126 body)
        exo_ray_dim          per-frame ray feature dim (default 39 = 13 keypoints * 3)
        dino_dim             DINO CLS dim (default 768)
        num_keypoints        K (default 13)
        embed_dim            transformer hidden dim
        num_layer_temporal   temporal transformer layers
        num_layer_spatial    spatial transformer layers
        nhead                attention heads
        window_size          T frames per training window
        spatial_normalization  same convention as EgoNet
        pe_type              'sinusoidal' or 'learned'
    """

    def __init__(
        self,
        input_dim_ego: int = 54,
        egonet_out_dim: int = 132,
        exo_ray_dim: int = 39,
        dino_dim: int = 768,
        num_keypoints: int = 13,
        embed_dim: int = 512,
        num_layer_temporal: int = 6,
        num_layer_spatial: int = 2,
        nhead: int = 8,
        window_size: int = 80,
        spatial_normalization: bool = True,
        pe_type: str = 'sinusoidal',
        ff_dim: int = 2048,
        dropout: float = 0.1,
        num_input: int = 3,
    ):
        super().__init__()
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.spatial_normalization = spatial_normalization
        self.num_keypoints = num_keypoints
        self.pe_type = pe_type
        # per-keypoint ray dim (3 for lifted rays); used to gate by score
        self.ray_kdim = exo_ray_dim // num_keypoints
        self.num_input = int(num_input)
        if self.num_input not in (1, 3):
            raise ValueError(f'num_input must be 1 or 3, got {num_input}')

        # Ego token: two-path additive embed for residual init.
        #   main path: ego features (60D after delta cat) -> embed_dim, normal init
        #   egonet path (optional): EgoNet output -> embed_dim, init to zero
        # Iter-0 ego_token equals no-EgoNet's; EgoNet contribution grows only if it
        # actually reduces loss. Guarantees joint-EgoNet >= no-EgoNet under SGD.
        self.use_egonet = egonet_out_dim > 0
        self.egonet_out_dim = egonet_out_dim
        self.ego_token_embed = nn.Linear(input_dim_ego + 2 * self.num_input, embed_dim)
        if self.use_egonet:
            self.egonet_token_embed = nn.Linear(egonet_out_dim, embed_dim)
            nn.init.zeros_(self.egonet_token_embed.weight)
            nn.init.zeros_(self.egonet_token_embed.bias)
        # Exo token: gated rays + valid flag (1) -> embed_dim
        self.exo_token_embed = nn.Linear(exo_ray_dim + 1, embed_dim)

        self.scorenet = ScoreNet(in_dim=dino_dim, hidden=512, k=num_keypoints)

        # Spatial transformer: 2 tokens per frame (ego, exo), self-attn fuses them.
        spatial_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, dim_feedforward=ff_dim, dropout=dropout,
            batch_first=True,
        )
        self.spatial_encoder = nn.TransformerEncoder(spatial_layer, num_layers=num_layer_spatial)

        # Temporal positional encoding
        if pe_type == 'sinusoidal':
            self.register_buffer('temporal_pe', _sinusoidal_pe(window_size, embed_dim))
        elif pe_type == 'learned':
            self.temporal_pe = nn.Parameter(torch.empty(window_size, embed_dim))
            nn.init.normal_(self.temporal_pe, std=0.02)
        else:
            raise ValueError(f'pe_type must be sinusoidal|learned, got {pe_type!r}')

        # Temporal transformer
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, dim_feedforward=ff_dim, dropout=dropout,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=num_layer_temporal)

        # Decoders
        self.global_orientation_decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 6)
        )
        self.joint_rotation_decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 126)
        )

    def _ego_features(self, sparse: torch.Tensor) -> torch.Tensor:
        """Build the ego feature: spatial-normalize head/wrist xy, then append
        2-d temporal deltas per joint per frame.

        sparse: (B, T, 54) for 3pt or (B, T, 18) for 1pt. Returns (B, T, 60) or (B, T, 20).
        """
        x = sparse.clone()
        if self.num_input == 1:
            # 1pt layout: [12:15] head pos (xy at 12:14)
            if self.spatial_normalization:
                head_xy = x[..., 12:14].clone().detach()
                x[..., 12:14] -= head_xy
            d0 = x[..., 12:14] - x[..., [0], 12:14]
            return torch.cat([x, d0], dim=-1)                                 # (B, T, 20)
        if self.spatial_normalization:
            head_xy = x[..., 36:38].clone().detach()
            x[..., 36:38] -= head_xy
            x[..., 39:41] -= head_xy
            x[..., 42:44] -= head_xy
        d0 = x[..., 36:38] - x[..., [0], 36:38]
        d1 = x[..., 39:41] - x[..., [0], 39:41]
        d2 = x[..., 42:44] - x[..., [0], 42:44]
        return torch.cat([x, d0, d1, d2], dim=-1)                             # (B, T, 60)

    def forward(self, batch: dict) -> dict:
        sparse = batch['sparse_input']                                        # (B, T, 54)
        exo_rays = batch['exo_rays']                                          # (B, T, 39) or (B, T, N, 39)
        dino_cls = batch['dino_cls']                                          # (B, T, 768) or (B, T, N, 768)
        bbox_valid = batch['bbox_valid'].to(sparse.dtype)                     # (B, T) or (B, T, N) -> float

        B, T, _ = sparse.shape

        # Exo input may be (B, T, D) or (B, T, N, D); promote 3D -> 4D (N=1) so one
        # code path handles any number of exo tokens.
        if exo_rays.dim() == 3:
            exo_rays = exo_rays.unsqueeze(2)                                  # (B, T, 1, 39)
            dino_cls = dino_cls.unsqueeze(2)                                  # (B, T, 1, 768)
            bbox_valid = bbox_valid.unsqueeze(2)                              # (B, T, 1)
        N = exo_rays.shape[2]

        exo_pad_mask = batch.get('exo_pad_mask', None)                        # (B, T, N) bool or None
        kdim = self.ray_kdim                                                  # 3 (lifted) or 2 (raw 2D)

        # 2) Ego token: main proj + zero-init EgoNet residual proj (iter-0: +0).
        ego_feat = self._ego_features(sparse)                                # (B, T, 60)
        ego_tok = self.ego_token_embed(ego_feat)                             # (B, T, D)
        if self.use_egonet and 'egonet_out' in batch:
            ego_tok = ego_tok + self.egonet_token_embed(batch['egonet_out'])

        # 3) Exo token(s): rays gated per-keypoint by the DINO ScoreNet.
        scores = self.scorenet(dino_cls)                                     # (B, T, N, K)
        rays = exo_rays.reshape(B, T, N, self.num_keypoints, kdim)
        gated = (rays * scores.unsqueeze(-1)).reshape(B, T, N, self.num_keypoints * kdim)
        exo_in = torch.cat([gated, bbox_valid.unsqueeze(-1)], dim=-1)         # (B, T, N, ray_dim+1)
        exo_tok = self.exo_token_embed(exo_in)                               # (B, T, N, D)

        # 4) Spatial fusion: per-frame self-attention over [ego, exo_1..N];
        #    readout = token 0 (ego).
        all_toks = torch.cat([ego_tok.unsqueeze(2), exo_tok], dim=2)         # (B, T, M, D)
        M = all_toks.shape[2]
        all_flat = all_toks.reshape(B * T, M, self.embed_dim)                # (B*T, M, D)
        if exo_pad_mask is not None:
            ego_pad = torch.zeros((B, T, 1), dtype=torch.bool, device=exo_pad_mask.device)
            kpm = torch.cat([ego_pad, exo_pad_mask], dim=-1).reshape(B * T, M)
            fused = self.spatial_encoder(all_flat, src_key_padding_mask=kpm)
        else:
            fused = self.spatial_encoder(all_flat)                           # (B*T, M, D)
        fused_ego = fused[:, 0, :].reshape(B, T, self.embed_dim)             # (B, T, D)
        # Aggregate per-keypoint scores across observers (mean) for downstream logging
        scores = scores.mean(dim=2)                                          # (B, T, K)

        # 6) Temporal transformer with PE
        fused_ego = fused_ego + self.temporal_pe[:T].unsqueeze(0)             # (B, T, D)
        out = self.temporal_encoder(fused_ego)                                # (B, T, D)

        # 7) Decode
        root_orient = self.global_orientation_decoder(out)                    # (B, T, 6)
        pose_body = self.joint_rotation_decoder(out)                          # (B, T, 126)
        return {'root_orient': root_orient, 'pose_body': pose_body, 'betas': None,
                'scores': scores}


# ==============================================================================
# AvatarNet: the top-level network (network_name: egoexomocap) = EgoNet -> FusionNet
# ==============================================================================
class AvatarNet(nn.Module):
    def __init__(self, egonet_arguments: dict,
                 keep_root_orient: bool = False,
                 keep_pose_body: bool = False,
                 keep_pos: bool = True,
                 **fusion_kwargs):
        super().__init__()
        self.egonet = EgoNet(**egonet_arguments)
        self.fusion = FusionNet(**fusion_kwargs)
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
