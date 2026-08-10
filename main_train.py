# --------------------------------------------
# Training entry point.
# EgoExoMoCap: Distributed Ego-Exo Human Motion Capture (ECCV 2026)
# Meta Reality Labs & ETH Zurich
# https://github.com/eth-siplab/EgoExoMoCap
# Contact: Jiaxi Jiang <jiaxi.jiang@inf.ethz.ch>
# Adapted from AvatarPoser and EgoPoser.
# Licensed under the MIT License (see LICENSE).
# --------------------------------------------

import os.path
import math
import argparse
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


def main(yaml_path='options/train_egoposer.yaml'):

    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, default=yaml_path, help='Path to option YAML file.')

    opt = option.parse(parser.parse_args().opt, is_train=True)

    paths = (path for key, path in opt['path'].items() if 'pretrained' not in key)
    if isinstance(paths, str):
        if not os.path.exists(paths):
            os.makedirs(paths)
    else:
        for path in paths:
            if not os.path.exists(path):
                os.makedirs(path)


    init_iter_default, init_path_default = option.find_last_checkpoint(opt['path']['models'])

    init_iter = opt['init_iter'] if opt['init_iter'] else init_iter_default

    init_path = init_path_default.replace(str(init_iter_default), str(init_iter)) if opt['init_iter'] else init_path_default

    opt['path']['pretrained_net'] = init_path if init_path is not None else opt['path']['pretrained_net']


    current_step = init_iter

    option.save(opt)
    opt = option.dict_to_nonedict(opt)

    logger_name = 'train'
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


    for phase, dataset_opt in opt['datasets'].items():

        if phase == 'train':
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            logger.info('Number of train images: {:,d}, iters: {:,d}'.format(len(train_set), train_size))
            train_loader = DataLoader(train_set,
                                      batch_size=dataset_opt['dataloader_batch_size'],
                                      shuffle=dataset_opt['dataloader_shuffle'],
                                      num_workers=dataset_opt['dataloader_num_workers'],
                                      drop_last=True,
                                      pin_memory=True)
        elif phase == 'test':
            test_set = define_Dataset(dataset_opt)
            test_loader = DataLoader(test_set, batch_size=dataset_opt['dataloader_batch_size'],
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)


    model = define_Model(opt)

    if opt['merge_bn'] and current_step > opt['merge_bn_startpoint']:
        logger.info('^_^ -----merging bnorm----- ^_^')
        model.merge_bnorm_test()

    logger.info(model.info_network())
    model.init_train()
    logger.info(model.info_params())


    if opt['test_mode']:
        test(model, test_loader, opt, logger,current_step)
        return

    for epoch in range(1000000):  
        for i, train_data in enumerate(train_loader):

            current_step += 1
            model.feed_data(train_data)
            model.optimize_parameters(current_step)
            model.update_learning_rate(current_step)

            if opt['merge_bn'] and opt['merge_bn_startpoint'] == current_step:
                logger.info('^_^ -----merging bnorm----- ^_^')
                model.merge_bnorm_train()
                model.print_network()


            if current_step % opt['train']['checkpoint_print'] == 0:
                logs = model.current_log()  # such as loss
                message = '<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> '.format(epoch, current_step, model.current_learning_rate())
                for k, v in logs.items():  # merge log information into message
                    message += '{:s}: {:.3e} '.format(k, v)
                logger.info(message)


            if current_step % opt['train']['checkpoint_save'] == 0:
                logger.info('Saving the model.')
                model.save(current_step)

            if current_step % opt['train']['checkpoint_test'] == 0:
                test(model, test_loader, opt, logger,current_step)

    logger.info('Saving the final model.')
    model.save('latest')
    logger.info('End of training.')



def test(model, test_loader, opt, logger, current_step):

    test_small = opt['test_small']
    if test_small:
        test_keywords = opt['test_keywords']


    rows = []   # per-sequence metric dicts (see utils/eval_metrics.py), averaged below

    for index, test_data in enumerate(tqdm(test_loader)):

        fname = test_data['filename']

        if test_small:
            if test_keywords not in fname[0]:
                continue

        model.feed_data(test_data)
        frame_length = model.sparse.shape[1]

        if frame_length<=80:
            continue

        model.test()
        body_parms_pred = model.current_prediction()
        body_parms_gt = model.current_gt()
        predicted_position = body_parms_pred['position']
        gt_position = body_parms_gt['position']

        save_trans = body_parms_pred['trans'].cpu().numpy()
        save_poses = torch.cat([body_parms_pred['root_orient'],body_parms_pred['pose_body']],dim=1).cpu().numpy()
        save_smpl_dir = os.path.join(opt['path']['smpl_pred'],str(current_step), fname[0].split('/')[-3], fname[0].split('/')[-2])

        if not os.path.exists(save_smpl_dir):
            os.makedirs(save_smpl_dir)
        filename = fname[0].split('/')[-1][:-4]
        save_smpl_parms_path = os.path.join(save_smpl_dir,'{}.npz'.format(filename))
        np.savez(save_smpl_parms_path, trans=save_trans, poses=save_poses)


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

        # Nymeria is 30 fps (Stage 1 SMPL_DT_NS = 1e9/30).
        FPS = 30.0
        row = sequence_metrics(predicted_position_eval, gt_position_eval, FPS)
        rows.append(row)

        if opt['print_all']:
            logger.info("testing the sample {}/{}".format(index, len(test_loader)))
            logger.info('Result of file {}:'.format(filename))
            logger.info('{} positional error: {:<.5f}'.format(fname, row['mpjpe']*100))
            logger.info('{} velocity error: {:<.5f}'.format(fname, row['mpjve']*100))


    m = mean_metrics(rows)

    # testing log
    logger.info('Iter:{:8,d}, MPJPE [cm]: {:<.5f}, Upper [cm]: {:<.5f}, Lower [cm]: {:<.5f}, MPJVE [cm/s]: {:<.5f} \n'.format(current_step, m['mpjpe']*100, m['mpjpe_upper']*100, m['mpjpe_lower']*100, m['mpjve']*100))


if __name__ == '__main__':
    main()
