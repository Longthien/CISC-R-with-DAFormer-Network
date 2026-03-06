# Obtained from: https://github.com/open-mmlab/mmsegmentation/tree/v0.16.0
# Modifications:
# - Provide args as argument to main()
# - Snapshot source code
# - Build UDA model instead of regular one

import argparse
import copy
import os
import os.path as osp
import sys
import time
import uuid
from datetime import datetime
import json
from mmcv import Config, get_git_hash
import mmcv
import torch
from mmcv.runner import init_dist
from mmcv.utils import Config, DictAction, get_git_hash
import glob

from mmcv.parallel import MMDataParallel
from mmseg.apis import single_gpu_test
import numpy as np
from PIL import Image

from mmseg import __version__
from mmseg.apis import set_random_seed, train_segmentor
from mmseg.datasets import build_dataset, build_dataloader
from mmseg.models.builder import build_train_model
from mmseg.utils import collect_env, get_root_logger
from mmseg.utils.collect_env import gen_code_archive
from mmcv.utils import print_log
from mmseg.models.ciscr import CISCSelector

def _build_dataloader(dataset_cfg, pipeline_cfg, shuffle=False, distributed=False, workers_per_gpu=4):
    """Helper function to build dataloader consistently across stages."""
    dataset_cfg = copy.deepcopy(dataset_cfg)
    dataset_cfg.pipeline = pipeline_cfg
    dataset = build_dataset(dataset_cfg)
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=workers_per_gpu,
        dist=distributed,
        shuffle=shuffle)
    return dataset, dataloader

def _build_datasets_with_val(train_cfg, val_cfg, train_pipeline, val_pipeline, workflow, num_classes=None):
    """Build training and validation datasets."""
    datasets = [build_dataset(train_cfg)]
    if len(workflow) == 2:
        val_cfg = copy.deepcopy(val_cfg)
        val_cfg.pipeline = val_pipeline
        datasets.append(build_dataset(val_cfg))
    return datasets

def _setup_stage_dir(work_dir, stage_name):
    """Create and return stage directory path."""
    stage_dir = osp.join(work_dir, stage_name)
    mmcv.mkdir_or_exist(stage_dir)
    return stage_dir

def _get_model_inference_wrapper(model, distributed):
    """Wrap model for inference with proper device handling."""
    if not distributed:
        return MMDataParallel(model, device_ids=[0])
    return model

def parse_args(args):
    parser = argparse.ArgumentParser(description='Train a segmentor')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--load-from', help='the checkpoint file to load weights from')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='custom options')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args(args)
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args

def labeling(model,
            data_loader,
            save_dir,
            ):
    model.eval()
    dataset = data_loader.dataset
    prog_bar = mmcv.ProgressBar(len(dataset))
    for i, data in enumerate(data_loader):
        with torch.no_grad():
            result = model(return_loss=False, **data)
        if isinstance(result, list):
            dataset.format_results(result, save_dir, [i])
        else:
            dataset.format_results([result], save_dir, [i])

        batch_size = len(result)
        for _ in range(batch_size):
            prog_bar.update()

def main(args):
    args = parse_args(args)

    cfg = Config.fromfile(args.config)

    if args.options is not None:
        cfg.merge_from_dict(args.options)
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    exp_name = f'{cfg["exp"]}'
    unique_name = f'{datetime.now().strftime("%y%m%d_%H%M")}_' \
                      f'{cfg["name"]}_{str(uuid.uuid4())[:5]}'
    cfg['git_rev'] = get_git_hash()
    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join(os.path.join('work_dirs', exp_name, unique_name))
    # Convert to absolute path to ensure consistency across all downstream uses
    cfg.work_dir = osp.abspath(cfg.work_dir)
    cfg.model.train_cfg.work_dir = cfg.work_dir

    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # dump config
    cfg.dump(osp.join(cfg.work_dir, unique_name + '.py'))
    # snapshot source code
    gen_code_archive(cfg.work_dir)
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info


    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    if args.seed is None and 'seed' in cfg:
        args.seed = cfg['seed']
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, deterministic: '
                    f'{args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.splitext(osp.basename(args.config))[0]
    
    # Cache commonly used config sections to avoid repeated deepcopy
    data_workers = cfg.data.get('workers_per_gpu', 4)
    labeled_data_cfg = cfg.data.train.labeled
    unlabeled_data_cfg = cfg.data.train.unlabeled
    val_data_cfg = cfg.data.val
    workflow = cfg.workflow
    
    stage1_cfg = copy.deepcopy(cfg)
    stage1_cfg.pop('ciscr')
    stage1_cfg['work_dir'] = _setup_stage_dir(cfg.work_dir, 'stage1')
    model = build_train_model(
        stage1_cfg, train_cfg=stage1_cfg.get('train_cfg'), test_cfg=stage1_cfg.get('test_cfg'))
    model.init_weights()

    logger.info(model)

    logger.info('Stage 1: Training with Labeled Data Only')

    cfg_labeled_dataset = copy.deepcopy(labeled_data_cfg)
    stage_1_datasets = _build_datasets_with_val(
        cfg_labeled_dataset, val_data_cfg, 
        cfg_labeled_dataset.pipeline, val_data_cfg.pipeline, 
        workflow)

    if stage1_cfg.checkpoint_config is not None:
        # save mmseg version, config file content and class names in
        # checkpoints as meta data
        stage1_cfg.checkpoint_config.meta = dict(
            mmseg_version=f'{__version__}+{get_git_hash()[:7]}',
            config=cfg.pretty_text,
            CLASSES=stage_1_datasets[0].CLASSES,
            PALETTE=stage_1_datasets[0].PALETTE)
    # add an attribute for visualization convenience
    model.CLASSES = stage_1_datasets[0].CLASSES
    # passing checkpoint meta for saving best checkpoint
    meta.update(stage1_cfg.checkpoint_config.meta)
    train_segmentor(
        model,
        stage_1_datasets,
        stage1_cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)
    logger.info('Stage 1: Training finished.')

    best_checkpoint_path = glob.glob(osp.join(stage1_cfg.work_dir, 'best_mIoU_*.pth'))[0]
    logger.info('Best checkpoint saved in ' + best_checkpoint_path)

    logger.info('Stage 2: Pseudo Labeling with CISCR')
    stage2_pseudo_dir = osp.join(_setup_stage_dir(cfg.work_dir, 'stage2'), 'pseudo_labels')
    mmcv.mkdir_or_exist(stage2_pseudo_dir)

    _, unlabeled_loader = _build_dataloader(
        unlabeled_data_cfg, val_data_cfg.pipeline, 
        distributed=distributed, workers_per_gpu=data_workers)

    model_eval = _get_model_inference_wrapper(model, distributed)
    labeling(model_eval, unlabeled_loader, stage2_pseudo_dir)
    logger.info(f'Wrote pseudo labels to {stage2_pseudo_dir} ')
    logger.info('Stage 2: Pseudo Labeling finished.')
    del model_eval  # Free memory

    logger.info('Stage 3: Selecting Labeled Images for Query with CISCR')
    # Prepare datasets
    labeled_dataset = stage_1_datasets[0]
    labeled_dataloader = build_dataloader(
        labeled_dataset,
        samples_per_gpu=1,
        workers_per_gpu=data_workers,
        dist=distributed,
        shuffle=False)

    cfg_labeled_val_dataset = copy.deepcopy(labeled_data_cfg)
    cfg_labeled_val_dataset.pipeline = cfg.labeled_ciscr_pipeline
    labeled_val_dataset = build_dataset(cfg_labeled_val_dataset)
    labeled_val_dataloader = build_dataloader(
        labeled_val_dataset,
        samples_per_gpu=1,
        workers_per_gpu=data_workers,
        dist=distributed,
        shuffle=False)
    unlabeled_data_cfg.img_dir = cfg.data.train.unlabeled.data_root
    unlabeled_data_cfg.data_root = None
    unlabeled_data_cfg.ann_dir = stage2_pseudo_dir
    unlabeled_data_cfg.split = unlabeled_data_cfg.split
    print_log(unlabeled_data_cfg, logger=get_root_logger())
    _, unlabeled_loader = _build_dataloader(
        unlabeled_data_cfg, cfg.labeled_ciscr_pipeline,
        distributed=distributed, workers_per_gpu=data_workers)

    stage3_work_dir = _setup_stage_dir(cfg.work_dir, 'stage3')
    cfg.data.train.ciscr_sampling.query_id_path = osp.join(stage3_work_dir, 'query_ids')
    cfg.data.train.ciscr_sampling.unlabeled_id_path = osp.join(stage3_work_dir, 'unlabeled_ids')
    mmcv.mkdir_or_exist(cfg.data.train.ciscr_sampling.query_id_path)
    mmcv.mkdir_or_exist(cfg.data.train.ciscr_sampling.unlabeled_id_path)

    CISCSelector(cfg, model, labeled_dataloader, labeled_val_dataloader, unlabeled_loader)

    query_ids = cfg.data.train.ciscr_sampling.query_id_path
    reliable_ids = osp.join(cfg.data.train.ciscr_sampling.unlabeled_id_path, 'reliable_ids.txt')

    logger.info('Stage 4: Training with CISCR')
    stage4_work_dir = _setup_stage_dir(cfg.work_dir, 'stage4')
    
    # Reuse cfg for stage 4 instead of deepcopy
    stage4_cfg = cfg

    logger.info('Stage 4.1: Training labeled images selected by CISCR')

    if not stage4_cfg.get('labeled_id_path', None):
        stage4_cfg.data.train.ciscr_sampling.labeled_id_path = stage4_cfg.data.train.labeled.split
    
    # Minimal copy only for this stage
    stage4_train_cfg = copy.deepcopy(stage4_cfg.data.train)
    stage4_train_cfg.unlabeled = copy.deepcopy(labeled_data_cfg)
    datasets = _build_datasets_with_val(
        stage4_train_cfg, val_data_cfg,
        stage4_train_cfg.pipeline, val_data_cfg.pipeline, 
        workflow)

    stage4_cfg.model.pretrained = best_checkpoint_path
    ciscr_model = build_train_model(
        stage4_cfg, train_cfg=stage4_cfg.get('train_cfg'), test_cfg=stage4_cfg.get('test_cfg'))
    ciscr_model.init_weights()
    ciscr_model.stage = 'labeled'

    train_segmentor(
        ciscr_model,
        datasets,
        stage4_cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)

    logger.info('Stage 4.2: Training all unlabeled images with CISCR')

    # Reuse and update config for stage 4.2
    stage42_train_cfg = copy.deepcopy(stage4_cfg.data.train)
    stage42_train_cfg.unlabeled.data_root = None
    stage42_train_cfg.unlabeled.img_dir = unlabeled_data_cfg.data_root
    stage42_train_cfg.unlabeled.ann_dir = stage2_pseudo_dir
    stage42_train_cfg.unlabeled.split = reliable_ids
    
    datasets = _build_datasets_with_val(
        stage42_train_cfg, val_data_cfg,
        stage42_train_cfg.pipeline, val_data_cfg.pipeline, 
        workflow)

    ciscr_model.stage = 'unlabeled'
    train_segmentor(
        ciscr_model,
        datasets,
        stage4_cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)

    logger.info('Stage 5: Pseudo Labeling all unlabeled images with CISCR')
    stage5_pseudo_dir = osp.join(_setup_stage_dir(cfg.work_dir, 'stage5'), 'pseudo_labels')
    mmcv.mkdir_or_exist(stage5_pseudo_dir)

    _, unlabeled_loader = _build_dataloader(
        unlabeled_data_cfg, val_data_cfg.pipeline,
        distributed=distributed, workers_per_gpu=data_workers)

    model_eval = _get_model_inference_wrapper(ciscr_model, distributed)
    labeling(model_eval, unlabeled_loader, stage5_pseudo_dir)
    logger.info(f'Wrote pseudo labels to {stage5_pseudo_dir} ')
    logger.info('Stage 5: Pseudo Labeling finished.')
    del model_eval  # Free memory

    logger.info('Stage 6: Training all unlabeled images with CISCR')
    _setup_stage_dir(cfg.work_dir, 'stage6')

    # Reuse config with minimal modifications
    stage6_train_cfg = copy.deepcopy(stage4_cfg.data.train)
    stage6_train_cfg.unlabeled.data_root = None
    stage6_train_cfg.unlabeled.img_dir = unlabeled_data_cfg.data_root
    stage6_train_cfg.unlabeled.ann_dir = stage5_pseudo_dir
    stage6_train_cfg.unlabeled.split = unlabeled_data_cfg.split

    datasets = _build_datasets_with_val(
        stage6_train_cfg, val_data_cfg,
        stage6_train_cfg.pipeline, val_data_cfg.pipeline, 
        workflow)
        
    ciscr_model.stage = 'unlabeled'
    train_segmentor(
        ciscr_model,
        datasets,
        stage4_cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)
    
    logger.info('Stage 6: Training finished. Pipeline complete.')


if __name__ == '__main__':
    main(sys.argv[1:])
