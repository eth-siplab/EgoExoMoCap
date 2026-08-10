# --------------------------------------------
# EgoNet: ego-only coarse-pose network (MLP-Mixer).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""EgoNet: the egocentric coarse-pose network (seq2seq, MLP-Mixer encoder).

Takes only the wearer's sparse head/wrist signal and predicts per-frame SMPL-H
pose. In EgoExoMoCap it is trained jointly with the fusion net and its output is
fed in as the ego residual. The encoder is a stack of MLP-Mixer blocks (no
self-attention); every output position can still see every input position via the
token-mixing MLP. Each block does:

    token-mixing  : MLP across time dim    (B, T, E) -> (B, T, E)
    channel-mixing: MLP across feature dim (B, T, E) -> (B, T, E)

This keeps the same temporal-mixing capability as a transformer (every output
position can see every input position) but removes attention.
"""
import math

import torch
import torch.nn as nn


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


class AvatarNet(nn.Module):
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
