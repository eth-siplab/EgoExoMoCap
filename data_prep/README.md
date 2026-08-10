# Data preparation

This turns the raw **Nymeria** and **EgoHumans** datasets into the per-sequence directory
schema the training/eval code reads (`dataset/nymeria_extracted/` and
`dataset/egohumans_extracted/`). Follow the steps top to bottom.

Every command is run **from the repo root** with `data_prep/shared` on the path:

```bash
export PYTHONPATH=.:data_prep/shared
```

---

## 1. Environment

Install everything into one environment (simplest); every command below is then just
`python`:

- `torch`, `transformers`, `human_body_prior` — GPU feature extraction + SMPL-H FK
- `projectaria_tools`, `nymeria` — Nymeria download + VRS reading
- `opencv-python`, `numpy`, `loguru` — video / array processing

See the top-level `requirements.txt`. Steps marked **[GPU]** need a CUDA GPU; **[SDK]**
steps read Aria VRS (need `projectaria_tools`/`nymeria`); unmarked steps are plain CPU.
If you keep the Aria SDK and torch in separate envs, run **[SDK]** steps in the SDK env
and everything else in the torch env.

### Pretrained backbones (obtain once; loaded from local paths)

- **ViTPose** (2D keypoints): the Hugging Face `transformers` implementation
  (`VitPoseForPoseEstimation`), checkpoint **`usyd-community/vitpose-base-simple`**
  (ViTPose-Base, classic decoder, COCO — the HF port, *not* the original
  ViTAE-Transformer/ViTPose repo). By default it is read from a local dir
  `third_party/vitpose_hf/vitpose-base-simple/`; populate it once with
  `huggingface-cli download usyd-community/vitpose-base-simple --local-dir <that dir>`
  (or pass the `usyd-community/...` id to `ViTPosePredictor(model_id=...)` to pull straight
  from the hub).
- **DINOv3** (visibility-gating feature, 768-d CLS): Meta's `dinov3` repo backbone
  `dinov3_vitb16` with the `lvd1689m` checkpoint (frozen; only the small ScoreNet is trained
  later). Clone the DINOv3 repo from https://github.com/facebookresearch/dinov3 to
  `third_party/dinov3_repo/` and put the weights at
  `.../dinov3_repo/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` (gated download
  from that repo / Meta's DINOv3 release).

Both are loaded from local paths (not auto-downloaded); the paths above are the defaults
(overridable via each predictor's `model_id` / `ckpt` argument).

**SMPL-H body models** — download from https://mano.is.tue.mpg.de/ (free registration;
"Extended SMPL+H model"), then place at
`third_party/body_models/smplh/{male,female,neutral}/model.npz` and
`third_party/body_models/smplh/SMPLH_NEUTRAL.npz`.

---

## 2. Configure paths (one place)

All paths live in **`data_prep/config.py`** — edit it once, or override any value with the
matching environment variable:

| constant | env var | meaning |
| --- | --- | --- |
| `REPO_ROOT` | `EGOEXO_REPO` | repo root (auto-detected) |
| `NYMERIA_RAW` | `NYMERIA_RAW` | where raw Nymeria is downloaded |
| `EGOHUMANS_ROOT` | `EGOHUMANS_ROOT` | raw EgoHumans dataset root |
| `NYMERIA_EXTRACTED` | `NYMERIA_EXTRACTED` | Nymeria output (loader reads this) |
| `EGOHUMANS_EXTRACTED` | `EGOHUMANS_EXTRACTED` | EgoHumans output |
| `SPLIT_JSON` | `EGOEXO_SPLIT` | `splits/egoexo_nymeria_split.json` |
| `NYMERIA_TRAIN_URLS` / `NYMERIA_TEST_URLS` / `NYMERIAPLUS_URLS` | same names | download manifests (below) |

---

## 3. Get the datasets

| dataset | download from | put at |
| --- | --- | --- |
| **Nymeria** (VRS + MPS) | request access at https://www.projectaria.com/datasets/nymeria/ and export the per-sequence **signed-URL JSONs** | manifests → `NYMERIA_TRAIN_URLS` / `NYMERIA_TEST_URLS`; the downloaders (step 4.1) then write raw data into `NYMERIA_RAW` |
| **NymeriaPlus** SMPL-H GT | the NymeriaPlus release (SMPL-H ground truth); export its signed-URL JSON | manifest → `NYMERIAPLUS_URLS` (downloaded into `NYMERIA_RAW/<seq>/body/`) |
| **EgoHumans** | https://github.com/rawalkhirodkar/egohumans (OAuth download; **no script here**) | `EGOHUMANS_ROOT` |

Which Nymeria sequences to fetch: the `train` / `test` lists in
`splits/egoexo_nymeria_split.json`. Signed URLs expire — re-export if a download 403s.

---

## 4. Nymeria pipeline

Run each step for **both** splits by setting `NYMERIA_SPLIT`. (`test` = the 60-seq
benchmark; `train` = the training sequences.)

```bash
# 4.1 [SDK] download raw sequences (VRS + MPS providers) and NymeriaPlus SMPL GT
python data_prep/nymeria/download_test_split_parallel.py
python data_prep/nymeria/download_train_split_parallel.py
python data_prep/nymeria/download_nymeriaplus_smpl.py

# 4.2 SMPL-H ground truth @ 30 fps from NymeriaPlus (establishes the meta.json /
#     timestamps grid every later step aligns to)
NYMERIA_SPLIT=test  python data_prep/nymeria/extract_smplh_30fps_from_nymeriaplus.py
NYMERIA_SPLIT=train python data_prep/nymeria/extract_smplh_30fps_from_nymeriaplus.py

# 4.3 [GPU] head + L/R wrist 6DoF from the GT SMPL-H (the FK "tracker" inputs).
#     Point it at the NymeriaPlus GT and name the output to match what the loader reads.
python data_prep/nymeria/extract_wearer_smplh_fk.py --split both \
    --input-smplh smplh_nymeriaplus.npz --output-fk wearer_smplh_fk_nymeriaplus.npz

# 4.4 [SDK] observer (exo) video + wearer/observer head-wrist + bbox
NYMERIA_SPLIT=test  python data_prep/nymeria/extract_observer_video.py
NYMERIA_SPLIT=train python data_prep/nymeria/extract_observer_video.py

# 4.5 [GPU] ViTPose 2D keypoints + DINOv3 CLS features from the observer video
NYMERIA_SPLIT=test  python data_prep/nymeria/extract_features_from_video.py
NYMERIA_SPLIT=train python data_prep/nymeria/extract_features_from_video.py
```

**Optional — EgoNet-derived bboxes** (`bbox_source: egonet`): re-detect the wearer using a
trained EgoNet's coarse pose, then recompute ViTPose/DINO on those crops. Needs a trained
model checkpoint; run it after you have one:

```bash
# [GPU] project a trained EgoNet's pose -> bbox, then rerun ViTPose/DINO on it
python data_prep/shared/extract_egonet_bboxes.py --opt <a Nymeria test config>
python data_prep/shared/rerun_vitpose_dino_egonet_bbox.py --test_root dataset/nymeria_extracted/test
```

---

## 5. EgoHumans pipeline (zero-shot eval set)

Produces Nymeria-schema pair-sequences under `EGOHUMANS_EXTRACTED`, then the same
ViTPose/DINO features. Run from the repo root (`PYTHONPATH=.:data_prep/shared`):

```bash
# 5.1 [GPU] build wearer/observer pair-sequences (FK tracker inputs, GT, meta)
python data_prep/egohumans/extract_egohumans_pairs_stage1.py            # [--scenes 04_basketball] [--limit N]

# 5.2 project GT joints -> bbox
python data_prep/egohumans/extract_egohumans_pairs_stage2_bbox.py

# 5.3 undistort + write observer video (pinhole)
python data_prep/egohumans/extract_egohumans_pairs_stage2_video.py --workers 4

# 5.4 [GPU] ViTPose + DINOv3 features
python data_prep/egohumans/extract_egohumans_pairs_stage3_features.py --gpus 0,1,2,3
```

---

## 6. Output schema (per sequence)

Each `dataset/{nymeria,egohumans}_extracted/<seq>/` ends up with:

```
meta.json  timestamps.csv          # timing grid (dt_ns, t_start_ns)
smplh_nymeriaplus.npz              # SMPL-H GT (betas, body_pose, trans)   [Nymeria]
wearer_smplh_fk*.npz               # head + L/R wrist 6DoF + joints_pos (FK from GT)
wearer_ego.npz                     # device head/wrist 6DoF                 [Nymeria]
observer.npz                       # observer camera K + world pose
observer_full.mp4                  # observer (exo) video
bbox.npz / bbox_egonet.npz         # wearer bbox in the observer view
vitpose.npz / vitpose_egonet.npz   # 13 body keypoints (2D)
dino_features.npz / dino_features_egonet.npz  # DINOv3 CLS per frame
```

The training/eval configs point `dataroot` at these directories.
