# ---------------------------------------------------------------
# Copyright (c) 2021-2022 ETH Zurich, Lukas Hoyer. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ---------------------------------------------------------------

# dataset settings
dataset_type = 'SyntheWorldDataset'
data_root = '/home/ubuntu/thien/dataset/OpenEarthMap'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (512, 512)
source_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(type='Resize', img_scale=(1024, 1024)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]
target_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(type='Resize', img_scale=(1024, 1024)),
    dict(type='RandomCrop', crop_size=crop_size),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='PhotoMetricDistortion'),  
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

labeled_ciscr_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 1024),
        # MultiScaleFlipAug is disabled by not providing img_ratios and
        # setting flip=False
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img', 'gt_semantic_seg']),
            dict(type='Collect', keys=['img', 'gt_semantic_seg']),
        ])
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 1024),
        # MultiScaleFlipAug is disabled by not providing img_ratios and
        # setting flip=False
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(
        type='CISCRDataset',
        labeled=dict(
            type='OpenEarthMapDataset',
            data_root='/home/ubuntu/thien/dataset/OpenEarthMap/OpenEarthMap_wo_xBD',
            img_dir='',
            ann_dir='',
            split='/home/ubuntu/thien/DAFormer/configs/split/train_50.txt',
            pipeline=source_train_pipeline),
        unlabeled=dict(
            type='OpenEarthMapDataset',
            data_root='/home/ubuntu/thien/dataset/OpenEarthMap/OpenEarthMap_wo_xBD',
            img_dir='',
            ann_dir='',
            split='/home/ubuntu/SITC/DAFormer/configs/splits/unlabeled_20.txt',
            pipeline=target_train_pipeline),
    ),
    val=dict(
            type='OpenEarthMapDataset',
            data_root='/home/ubuntu/thien/dataset/OpenEarthMap/OpenEarthMap_wo_xBD',
            img_dir='',
            ann_dir='',
            split='/home/ubuntu/SITC/DAFormer/configs/splits/val.txt',
            pipeline=test_pipeline),
    test=dict(
        type='OpenEarthMapDataset',
        data_root='/home/ubuntu/thien/dataset/OpenEarthMap/OpenEarthMap_wo_xBD',
        img_dir='',
        ann_dir='',
        split='/home/ubuntu/SITC/DAFormer/configs/splits/val.txt',
        pipeline=test_pipeline))
