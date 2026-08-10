# --------------------------------------------
# Download NymeriaPlus SMPL-H ground truth.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------
"""Download NymeriaPlus body_processed zips for all sequences in the URL JSON,
extract only xdata_smpl_neutral.npz into <NYMERIA_RAW>/<seq>/body/.
Skips MHR (.glb) to save ~70 GiB.
"""

import hashlib
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from data_prep import config as cfg
from zipfile import ZipFile

import requests
from loguru import logger

URL_JSON = cfg.NYMERIAPLUS_URLS
OUT_ROOT = cfg.NYMERIA_RAW   # merge into existing dirs
WORKERS = 8
TARGET_MEMBER = 'body/xdata_smpl_neutral.npz'  # the only file we keep


def setup_logger():
    logger.remove()
    logger.add(sys.stdout, format='<green>{time:HH:mm:ss}</green> <level>{level: <7}</level> {message}', level='INFO')


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch_one(seq: str, info: dict) -> tuple[str, str, int, float]:
    """Returns (seq, status, bytes_downloaded, seconds)."""
    target = OUT_ROOT / seq / TARGET_MEMBER
    stamp  = OUT_ROOT / seq / 'logs' / 'nymeriaplus_smpl_motion'
    if stamp.is_file() and target.is_file():
        return seq, 'IGNORED', 0, 0.0

    if info.get('file_size_bytes', 0) < 1000:
        return seq, 'PLACEHOLDER', 0, 0.0

    t0 = time.time()
    url = info['download_url']
    expected_sha = info['sha1sum']
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix='.zip', delete=False, dir='/tmp') as tf:
        try:
            r = requests.get(url, stream=True, timeout=120)
            r.raise_for_status()
            for chunk in r.iter_content(1 << 20):
                tf.write(chunk)
            tf.flush()
            n_bytes = tf.tell()
            tmp = Path(tf.name)
        except Exception as e:
            tmp = Path(tf.name)
            tmp.unlink(missing_ok=True)
            return seq, f'NET_ERROR: {e}', 0, time.time() - t0

    try:
        if sha1_file(tmp) != expected_sha:
            tmp.unlink(missing_ok=True)
            return seq, 'SHA1_MISMATCH', n_bytes, time.time() - t0
        with ZipFile(tmp) as zf:
            members = zf.namelist()
            if TARGET_MEMBER not in members:
                tmp.unlink(missing_ok=True)
                return seq, f'MISSING_MEMBER ({members})', n_bytes, time.time() - t0
            with zf.open(TARGET_MEMBER) as src, open(target, 'wb') as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk: break
                    dst.write(chunk)
        stamp.touch()
        return seq, 'SUCCESS', n_bytes, time.time() - t0
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    setup_logger()
    plus = json.load(open(URL_JSON))['sequences']
    seqs = sorted(plus.keys())

    tasks = []
    for s in seqs:
        info = plus[s].get('body_processed')
        if info is None:
            logger.warning(f'{s}: no body_processed entry')
            continue
        tasks.append((s, info))

    total_bytes = sum(t[1].get('file_size_bytes', 0) for t in tasks)
    logger.info(f'Sequences: {len(tasks)} | total download: {total_bytes/2**30:.2f} GiB | workers: {WORKERS}')

    counts = {'SUCCESS': 0, 'IGNORED': 0, 'PLACEHOLDER': 0, 'NET_ERROR': 0, 'SHA1_MISMATCH': 0, 'OTHER': 0}
    started = time.time()
    bytes_done = 0
    last_report = started

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = [ex.submit(fetch_one, *t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            seq, status, nb, dt = fut.result()
            key = status if status in counts else 'OTHER'
            counts[key] += 1
            bytes_done += nb
            if status not in ('IGNORED',):
                rate = (nb / 2**20) / dt if dt > 0 else 0
                logger.info(f'[{i}/{len(tasks)}] {seq}: {status} ({nb/2**20:.0f} MiB, {dt:.1f}s, {rate:.0f} MiB/s)')
            now = time.time()
            if now - last_report >= 60:
                rate = bytes_done / (now - started)
                eta = (total_bytes - bytes_done) / rate if rate > 0 else float('inf')
                logger.info(f'PROGRESS {i}/{len(tasks)} | {bytes_done/2**30:.1f}/{total_bytes/2**30:.1f} GiB | ETA {eta/60:.1f}min')
                last_report = now

    logger.info(f'Done in {(time.time()-started)/60:.1f} min')
    logger.info(f'Counts: {counts}')


if __name__ == '__main__':
    main()
