# --------------------------------------------
# DINOv3 CLS-feature encoder.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""DINOv3 ViT-B/16 image encoder for the visibility-gating module.

We use the 768-dim CLS token from DINOv3 ViT-B
(`facebook/dinov3-vitb16-pretrain-lvd1689m`). The model is frozen; only the
downstream ScoreNet (MLP 768->512->K) is trained.

Loads from local weights at
`third_party/dinov3_repo/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`
using the official architecture from `third_party/dinov3_repo`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

_DINOV3_REPO = Path(__file__).resolve().parents[2] / 'third_party' / 'dinov3_repo'
if str(_DINOV3_REPO) not in sys.path:
    sys.path.insert(0, str(_DINOV3_REPO))

from dinov3.hub.backbones import dinov3_vitb16  # noqa: E402

DEFAULT_CKPT = _DINOV3_REPO / 'checkpoints' / 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'

# DINOv3 uses ImageNet stats
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoV3Encoder:
    def __init__(
        self,
        ckpt: str | Path = DEFAULT_CKPT,
        image_size: int = 224,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.device = torch.device(device)
        self.model = dinov3_vitb16(weights=str(ckpt), check_hash=False).eval().to(self.device, dtype=dtype)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.transform = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    @torch.inference_mode()
    def cls(self, image: Image.Image | np.ndarray) -> torch.Tensor:
        """Return the CLS token (1, 768)."""
        return self.batch_cls([image])

    @torch.inference_mode()
    def batch_cls(self, images: list[Image.Image | np.ndarray]) -> torch.Tensor:
        """Batched CLS extraction. Returns (B, 768)."""
        tensors = []
        for im in images:
            if isinstance(im, np.ndarray):
                im = Image.fromarray(im)
            tensors.append(self.transform(im.convert('RGB')))
        x = torch.stack(tensors, dim=0).to(self.device, dtype=next(self.model.parameters()).dtype)
        out = self.model(x, is_training=True)
        return out['x_norm_clstoken']
