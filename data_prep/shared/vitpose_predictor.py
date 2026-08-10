# --------------------------------------------
# ViTPose 2D body-keypoint predictor.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""ViTPose 2D body keypoint predictor.

Loads `usyd-community/vitpose-base-simple` from Hugging Face.
We use K=13 body keypoints, a subset of COCO-17: COCO indices are mapped to
these 13 (Head, L/R Shoulder, L/R Elbow, L/R Wrist, L/R Hip, L/R Knee,
L/R Ankle).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, VitPoseForPoseEstimation

DEFAULT_VITPOSE_DIR = Path(__file__).resolve().parents[2] / 'third_party' / 'vitpose_hf' / 'vitpose-base-simple'

# COCO-17 keypoint order:
# 0:nose 1:l_eye 2:r_eye 3:l_ear 4:r_ear
# 5:l_shoulder 6:r_shoulder 7:l_elbow 8:r_elbow 9:l_wrist 10:r_wrist
# 11:l_hip 12:r_hip 13:l_knee 14:r_knee 15:l_ankle 16:r_ankle
COCO_TO_PAPER13 = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
PAPER_KEYPOINT_NAMES = [
    'Head',
    'L_Shoulder', 'R_Shoulder',
    'L_Elbow', 'R_Elbow',
    'L_Wrist', 'R_Wrist',
    'L_Hip', 'R_Hip',
    'L_Knee', 'R_Knee',
    'L_Ankle', 'R_Ankle',
]


@dataclass
class Keypoints:
    xy: np.ndarray       # (N, K, 2) pixel coords in original image
    scores: np.ndarray   # (N, K) confidence in [0, 1]


class ViTPosePredictor:
    def __init__(
        self,
        model_id: str | Path = DEFAULT_VITPOSE_DIR,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(str(model_id))
        self.model = VitPoseForPoseEstimation.from_pretrained(
            str(model_id), torch_dtype=dtype
        ).eval().to(self.device)

    @torch.inference_mode()
    def __call__(
        self,
        image: Image.Image | np.ndarray,
        boxes_xyxy: np.ndarray,
    ) -> Keypoints:
        """Single-image API. boxes_xyxy: (N, 4) in pixel coords."""
        return self.batch([image], [boxes_xyxy])[0]

    @torch.inference_mode()
    def batch(
        self,
        images: list[Image.Image | np.ndarray],
        boxes_xyxy_list: list[np.ndarray],
    ) -> list[Keypoints]:
        """Batched API. Each element of `boxes_xyxy_list` is (N_i, 4) for image i.

        Typically each call is one bbox per image, so N_i == 1 for all i.
        """
        pil_images = [Image.fromarray(im) if isinstance(im, np.ndarray) else im for im in images]
        boxes_xywh_list = [
            np.stack(
                [bx[:, 0], bx[:, 1], bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]],
                axis=-1,
            ).tolist()
            for bx in boxes_xyxy_list
        ]
        inputs = self.processor(pil_images, boxes=boxes_xywh_list, return_tensors='pt')
        model_dtype = next(self.model.parameters()).dtype
        inputs = {
            k: v.to(self.device, dtype=model_dtype if v.is_floating_point() else None)
            for k, v in inputs.items()
        }
        outputs = self.model(**inputs)
        results = self.processor.post_process_pose_estimation(outputs, boxes=boxes_xywh_list)

        K = 13
        out: list[Keypoints] = []
        for per_image in results:
            n = len(per_image)
            xy = np.zeros((n, K, 2), dtype=np.float32)
            sc = np.zeros((n, K), dtype=np.float32)
            for i, r in enumerate(per_image):
                xy[i] = r['keypoints'].cpu().numpy()[COCO_TO_PAPER13]
                sc[i] = r['scores'].cpu().numpy()[COCO_TO_PAPER13]
            out.append(Keypoints(xy=xy, scores=sc))
        return out
