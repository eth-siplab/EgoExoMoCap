# --------------------------------------------
# Evaluation entry point.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Adapted from AvatarPoser and EgoPoser.
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------

import os.path
import argparse
import json
import random
import numpy as np
import logging
import torch
from torch.utils.data import DataLoader
from utils import utils_logger
from utils import utils_option as option
from data_loaders.select_dataset import define_Dataset
from models.select_model import define_Model
from utils.eval_metrics import sequence_metrics, mean_metrics
from tqdm import tqdm


def main(yaml_path='options/test_egoposer.yaml'):

    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, default=yaml_path, help='Path to option YAML file.')
    parser.add_argument('--multi_observer', action='store_true',
                        help='Multi-observer fusion eval: for wearers seen by >=2 observers at once, '
                             'fuse all observer views and report the per-scene fused MPJPE '
                             '(see utils/multi_observer.py). Optionally restrict scenes with --protocol.')
    parser.add_argument('--protocol', type=str, default='',
                        help='(multi-observer) JSON subset of scenes/wearers, e.g. '
                             'splits/egohumans_multiobs_protocol.json.')
    parser.add_argument('--trust', type=float, default=0.65,
                        help='(multi-observer) observer gating threshold.')
    args = parser.parse_args()

    opt = option.parse(args.opt, is_train=True)

    paths = (path for key, path in opt['path'].items() if 'pretrained' not in key)
    if isinstance(paths, str):
        if not os.path.exists(paths):
            os.makedirs(paths)
    else:
        for path in paths:
            if not os.path.exists(path):
                os.makedirs(path)


    opt['path']['pretrained'] = opt['pretrained_model']


    current_step = 0

    option.save(opt)
    opt = option.dict_to_nonedict(opt)

    logger_name = 'test'
    utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
    logger = logging.getLogger(logger_name)

    seed = opt['train']['manual_seed']
    if seed is None:
        seed = random.randint(1, 10000)
    logger.info('Random seed: {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


    dataset_opt = opt['datasets']['test']

    test_set = define_Dataset(dataset_opt)
    test_loader = DataLoader(test_set, batch_size=dataset_opt['dataloader_batch_size'],
                                shuffle=False, num_workers=1,
                                drop_last=False, pin_memory=True)

    model = define_Model(opt)

    model.load(test=True)

    logger.info(model.info_network())
    logger.info(model.info_params())

    # Multi-observer fusion eval is a separate loop (groups wearers seen by >=2 observers and
    # fuses their views); it shares nothing with the per-sequence loop below, so dispatch here.
    if args.multi_observer:
        from utils import multi_observer
        multi_observer.run(opt, model, test_set, logger,
                           protocol=args.protocol, trust=args.trust)
        return


    test_small = opt['test_small']
    if test_small:
        test_keywords = opt['test_keywords']


    # Per-sequence metric dicts (see utils/eval_metrics.py); averaged and logged below.
    rows = []

    for index, test_data in enumerate(tqdm(test_loader)):

        fname = test_data['filename']

        if test_small:
            if test_keywords not in fname[0]:
                continue

        model.feed_data(test_data)
        frame_length = model.sparse.shape[1]

        # skip sequences shorter than one inference window (can't form a full chunk)
        min_len = int(opt['datasets']['test']['window_size'])
        if frame_length < min_len:
            continue

        model.test()
        body_parms_pred = model.current_prediction()
        predicted_position = body_parms_pred['position']

        # Save predicted SMPL params (world frame, anchored at the device CPF head).
        save_trans = body_parms_pred['trans'].cpu().numpy()
        save_poses = torch.cat([body_parms_pred['root_orient'],body_parms_pred['pose_body']],dim=1).cpu().numpy()
        save_smpl_dir = os.path.join(opt['path']['smpl_pred'],str(current_step), fname[0].split('/')[-3], fname[0].split('/')[-2])

        if not os.path.exists(save_smpl_dir):
            os.makedirs(save_smpl_dir)
        filename = fname[0].split('/')[-1][:-4]
        save_smpl_parms_path = os.path.join(save_smpl_dir,'{}.npz'.format(filename))
        np.savez(save_smpl_parms_path, trans=save_trans, poses=save_poses)

        body_parms_gt = model.current_gt()
        gt_position = body_parms_gt['position']

        save_trans_gt = body_parms_gt['trans'].cpu().numpy()
        save_poses_gt = torch.cat([body_parms_gt['root_orient'],body_parms_gt['pose_body']],dim=1).cpu().numpy()
        save_smpl_gt_dir = os.path.join(opt['path']['smpl_pred'],'gt', fname[0].split('/')[-3], fname[0].split('/')[-2])

        if not os.path.exists(save_smpl_gt_dir):
            os.makedirs(save_smpl_gt_dir)
        filename = fname[0].split('/')[-1][:-4]
        save_smpl_parms_gt_path = os.path.join(save_smpl_gt_dir,'{}.npz'.format(filename))
        np.savez(save_smpl_parms_gt_path, trans=save_trans_gt, poses=save_poses_gt)


        gt_position_eval = gt_position
        predicted_position_eval = predicted_position

        # FPS must match the data's native rate so MPJVE and jitter are reported in
        # SI units (cm/s, m/s^3). Read from per-seq meta.json (`dt_ns`) so mixed
        # frame-rate datasets (Nymeria 30 Hz, EgoHumans 20 Hz, etc.) report correctly.
        seq_dir = os.path.dirname(fname[0])
        meta_path = os.path.join(seq_dir, 'meta.json')
        try:
            with open(meta_path) as f:
                _meta = json.load(f)
            FPS = 1e9 / float(_meta['dt_ns'])
        except Exception:
            FPS = 30.0  # fallback for any seq without meta
        row = sequence_metrics(predicted_position_eval, gt_position_eval, FPS)
        rows.append(row)

        if opt['print_all']:
            logger.info("testing the sample {}/{}".format(index, len(test_loader)))
            logger.info('Result of file {}:'.format(filename))
            logger.info('{} positional error: {:<.5f}'.format(fname, row['mpjpe']*100))
            logger.info('{} velocity error: {:<.5f}'.format(fname, row['mpjve']*100))


    m = mean_metrics(rows)

    # Test log — MPJPE / U-PE / L-PE / MPJVE / Jitter.
    logger.info(
        'MPJPE [cm]: {:<.3f}, U-PE [cm]: {:<.3f}, L-PE [cm]: {:<.3f}, '
        'MPJVE [cm/s]: {:<.3f}, Jitter [10^2 m/s^3]: {:<.3f}'.format(
            m['mpjpe']*100, m['mpjpe_upper']*100, m['mpjpe_lower']*100,
            m['mpjve']*100, m['jitter']*1e-2,
        )
    )


if __name__ == '__main__':
    main()
