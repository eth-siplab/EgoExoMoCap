# --------------------------------------------
# Download the Nymeria test split.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Parallel download for the EgoExoMoCap 60-sequence test split.

Replaces the sequential nymeria.DownloadManager with a ThreadPoolExecutor
that calls DlLink.get() concurrently. Reuses upstream sha1 verification,
zip extraction, and stamp-file logic.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from data_prep import config as cfg

import tqdm as _tqdm
_orig_tqdm = _tqdm.tqdm
class _SilentTqdm(_orig_tqdm):
    def __init__(self, *a, **kw):
        kw['disable'] = True
        super().__init__(*a, **kw)
_tqdm.tqdm = _SilentTqdm

from loguru import logger
from nymeria.definitions import DataGroups
from nymeria.download_utils import DlLink, DlStatus, DlConfig

# Bump chunk size from 8 KiB to 1 MiB; 8 KiB caused severe GIL contention
# under thread-pool concurrency (parallel @ 8 workers was slower than single).
DlConfig.CHUCK_SIZE_BYTE._value_ = 1 << 20

URL_JSON = cfg.NYMERIA_TEST_URLS
OUT_ROOT = cfg.NYMERIA_RAW
WORKERS = 8

GROUPS = [
    DataGroups.LICENSE,
    DataGroups.metadata_json,
    DataGroups.body_motion,
    DataGroups.recording_head,
    DataGroups.recording_head_data_data_vrs,
    DataGroups.recording_lwrist,
    DataGroups.recording_rwrist,
    DataGroups.recording_observer,
    DataGroups.recording_observer_data_data_vrs,
    DataGroups.narration_motion_narration_csv,
    DataGroups.narration_atomic_action_csv,
    DataGroups.narration_activity_summarization_csv,
    DataGroups.semidense_observations,
]


def setup_logger():
    logger.remove()
    logger.add(
        sys.stdout,
        format='<green>{time:HH:mm:ss}</green> <level>{level: <7}</level> {message}',
        level='INFO',
    )


def fetch_one(seq_name: str, dg: DataGroups, dl_info: dict) -> tuple[str, str, DlStatus, float, int]:
    outdir = OUT_ROOT / seq_name
    flag = outdir / 'logs' / dg.name
    if flag.is_file():
        return seq_name, dg.name, DlStatus.IGNORED, 0.0, 0

    dl = DlLink(**{**dl_info, 'data_group': dg})
    t0 = time.time()
    try:
        dl.get(outdir, ignore_existing=True)
    except Exception as e:
        logger.error(f'{seq_name}/{dg.name}: {e}')
    return seq_name, dg.name, dl.status, time.time() - t0, dl.file_size_bytes


def main() -> None:
    setup_logger()

    with open(URL_JSON) as f:
        seqs = json.load(f)['sequences']

    selected = set(GROUPS) | {DataGroups.LICENSE, DataGroups.metadata_json}
    tasks = []
    for seq_name, dgs in seqs.items():
        for dg in selected:
            if dg.name in dgs:
                tasks.append((seq_name, dg, dgs[dg.name]))

    n_total = len(tasks)
    total_bytes = sum(dl_info['file_size_bytes'] for _, _, dl_info in tasks)
    logger.info(f'Tasks: {n_total} files | total size (incl. already-stamped): {total_bytes / 2**30:.1f} GiB')
    logger.info(f'Output: {OUT_ROOT} | workers: {WORKERS}')

    counts = {s.name: 0 for s in DlStatus}
    bytes_done = 0
    started = time.time()
    last_report = started

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = [ex.submit(fetch_one, *t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            seq, group, status, dt, sz = fut.result()
            counts[status.name] += 1
            if status in (DlStatus.SUCCESS, DlStatus.IGNORED):
                bytes_done += sz
            if status not in (DlStatus.IGNORED,):
                rate = (sz / 2**20) / dt if dt > 0 else 0
                logger.info(f'[{i}/{n_total}] {seq}/{group} -> {status.name} ({sz/2**20:.0f} MiB, {dt:.1f}s, {rate:.0f} MiB/s)')

            now = time.time()
            if now - last_report >= 60:
                elapsed = now - started
                gib_done = bytes_done / 2**30
                gib_total = total_bytes / 2**30
                rate = gib_done / (elapsed / 3600) if elapsed > 0 else 0
                eta_h = (gib_total - gib_done) / rate if rate > 0 else float('inf')
                logger.info(f'PROGRESS {i}/{n_total} | {gib_done:.1f}/{gib_total:.1f} GiB | {rate:.1f} GiB/h | ETA {eta_h:.1f}h')
                last_report = now

    elapsed = time.time() - started
    logger.info(f'Done in {elapsed/3600:.2f}h')
    logger.info(f'Counts: {counts}')


if __name__ == '__main__':
    main()
