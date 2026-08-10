# --------------------------------------------
# Data-prep path configuration (set all paths here).
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Central configuration for the data-prep pipeline — set your paths here, once.

Every data_prep script imports these constants, so paths live in ONE place. Each value
also accepts an environment-variable override (shown in [brackets]) for cluster runs
without editing this file.
"""
import os
from pathlib import Path


def _p(env: str, default) -> Path:
    return Path(os.environ.get(env, str(default)))


# Release repo root (auto-detected as this file's parent-parent).        [EGOEXO_REPO]
REPO_ROOT = _p('EGOEXO_REPO', Path(__file__).resolve().parents[1])

# ---- raw source datasets (download / obtain separately) ----
# Raw Nymeria download target (VRS + MPS providers land here).           [NYMERIA_RAW]
NYMERIA_RAW = _p('NYMERIA_RAW', REPO_ROOT / 'dataset' / 'nymeria_raw')
# EgoHumans raw dataset root (obtain separately; OAuth download).        [EGOHUMANS_ROOT]
EGOHUMANS_ROOT = _p('EGOHUMANS_ROOT', Path.home() / 'Datasets' / 'EgoHumans')

# ---- extracted datasets (this pipeline writes them; the loader reads them) ----
NYMERIA_EXTRACTED = _p('NYMERIA_EXTRACTED', REPO_ROOT / 'dataset' / 'nymeria_extracted')      # [NYMERIA_EXTRACTED]
EGOHUMANS_EXTRACTED = _p('EGOHUMANS_EXTRACTED', REPO_ROOT / 'dataset' / 'egohumans_extracted')  # [EGOHUMANS_EXTRACTED]

# ---- sequence split (keys: train / val / test) ----
SPLIT_JSON = _p('EGOEXO_SPLIT', REPO_ROOT / 'splits' / 'egoexo_nymeria_split.json')

# ---- Nymeria / NymeriaPlus download URL manifests ----
# Signed-URL JSONs exported from the Nymeria portal (not shipped; the URLs expire).
NYMERIA_TRAIN_URLS = _p('NYMERIA_TRAIN_URLS', REPO_ROOT / 'egoexo_train_urls.json')
NYMERIA_TEST_URLS = _p('NYMERIA_TEST_URLS', REPO_ROOT / 'egoexo_test_urls.json')
NYMERIAPLUS_URLS = _p('NYMERIAPLUS_URLS', REPO_ROOT / 'nymeria_plus_download_urls.json')
