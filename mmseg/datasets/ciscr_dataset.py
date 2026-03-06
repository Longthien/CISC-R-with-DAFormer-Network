import json
import os.path as osp
import os
import random

import mmcv
import numpy as np
import torch

from . import CityscapesDataset
from .builder import DATASETS


def get_ciscr_ids(list_root, num_classes):
    id_to_cls = {}
    for i in range(num_classes):
        id_to_cls[i] = []
        cls_file = osp.join(list_root, str(i) + '.txt')
        if osp.exists(cls_file):
            with open(cls_file, 'r') as f:
                ids = f.read().splitlines()
            id_to_cls[i] = ids
    return id_to_cls

@DATASETS.register_module()
class CISCRDataset(object):

    def __init__(self, labeled, unlabeled, cfg):
        self.labeled = labeled
        self.unlabeled = unlabeled
        self.ignore_index = unlabeled.ignore_index
        self.CLASSES = unlabeled.CLASSES
        self.PALETTE = unlabeled.PALETTE
        assert unlabeled.ignore_index == labeled.ignore_index
        assert unlabeled.CLASSES == labeled.CLASSES
        assert unlabeled.PALETTE == labeled.PALETTE
        self.reduce_zero_label = self.labeled.reduce_zero_label

        ciscr_cfg = cfg.get('ciscr_sampling')
        self.ciscr_enabled = ciscr_cfg is not None
        if self.ciscr_enabled:
            self.data_root = labeled.data_root + '/'
            self.labeled_path = ciscr_cfg['labeled_id_path']
            with open(self.labeled_path, 'r') as f:
                self.labeled_ids = f.read().splitlines()

            self.cls_id_path = ciscr_cfg['query_id_path']
            self.id_to_cls = get_ciscr_ids(self.cls_id_path, len(self.CLASSES))
            self.max_num_select = ciscr_cfg.get('max_num_select', 1)


    def delete_low(self, set, mask, pro=0.03):
        set = list(set)
        if 255 in set:
            set.remove(255)
        mask_arr = np.asarray(mask)
        if len(mask_arr.shape) == 3:
            mask_arr = mask_arr.squeeze()     
        h, w = mask_arr.shape
        new_set = []
        for cls in set:
            cls_mask = (mask_arr == cls)
            cls_num = np.sum(cls_mask)
            if cls_num / (h * w) >= pro:
                new_set.append(cls)
        return new_set

    def get_pair_idx(self, mask):
        mask = np.asarray(mask)
        set1 = list(np.unique(mask))
        set1 = self.delete_low(set1, mask)

        cls_ids_all = []
        for index in set1:
            cls_ids = self.id_to_cls[index]
            cls_ids_all += cls_ids
        pair_name = random.sample(cls_ids_all, 1)[0]
        if len(pair_name.split('.'))==2:
            pair_name = pair_name.split('.')[0]
        
        pair_idx = self.labeled_ids.index(pair_name.replace(self.data_root, ''))

        return pair_idx, set1

    def get_map(self, mask1, pair_idx, set1, max_num_select):

        labeled_data = self.labeled[pair_idx]
        mask2 = labeled_data['gt_semantic_seg'].data

        mask1 = np.asarray(mask1).squeeze()

        mask2 = np.asarray(mask2).squeeze()
        set2 = list(np.unique(mask2))
        set2 = self.delete_low(set2, mask2)
        
        selected_classes = list(set(set1) & set(set2))
        # TODO: avoid the select cls not exist in pair img caused by cropping
        # solution: re-sample (Now just pass zero map)

        # while len(selected_classes) == 0:
        #     labeled_data = self.labeled[pair_idx]
        #     mask2 = labeled_data['gt_semantic_seg']
        #     mask2 = np.asarray(mask2)
        #     set2 = list(np.unique(mask2))
        #     selected_classes = list(set(set1) & set(set2))


        pair_mask_np = np.asarray(mask2).squeeze()
        h, w = mask1.shape

        # ensure pair mask has same shape as mask1 (nearest neighbor resize for labels)
        if pair_mask_np.shape != mask1.shape:
            try:
                pair_mask_np = mmcv.imresize(pair_mask_np.astype(np.uint8), (w, h), interpolation='nearest')
                pair_mask_np = np.asarray(pair_mask_np)
            except Exception:
                pair_mask_np = np.asarray(pair_mask_np)

        # get map (use integer masks)
        zeros = np.zeros((h, w), dtype=np.uint8)
        map1 = zeros.copy()
        map2 = zeros.copy()

        num_select = 0
        random.shuffle(selected_classes)
        for c in selected_classes:
            if num_select >= max_num_select:
                break
            cls_mask1 = (mask1 == c)
            cls_mask2 = (pair_mask_np == c)
            if np.sum(cls_mask1) == 0 or np.sum(cls_mask2) == 0:
                continue
            map1[cls_mask1] = 1
            map2[cls_mask2] = 1
            num_select += 1
            
        map1 = torch.from_numpy(map1).long()
        map2 = torch.from_numpy(map2).long()
        return labeled_data, map1, map2

    def get_ciscr_sample(self, idx):
        unlabeled_data = self.unlabeled[idx]
        unlabeled_img = unlabeled_data['img'].data
        unlabeled_mask = unlabeled_data['gt_semantic_seg'].data

        pair_idx, selected_classes = self.get_pair_idx(unlabeled_mask)
        labeled_data, map1, map2 = self.get_map(unlabeled_mask, pair_idx, selected_classes, self.max_num_select)

        return {
            **labeled_data,
            'unlabeled_img': unlabeled_img,
            'unlabeled_gt_semantic_seg': unlabeled_mask,
            'unlabeled_img_metas': unlabeled_data['img_metas'],
            'labeled_map': map1,
            'unlabeled_map': map2,
            
        }

    def __getitem__(self, idx):
        if self.ciscr_enabled:
            return self.get_ciscr_sample(idx)

        else:
            unlabeled_idx = idx // len(self.unlabeled)
            labeled_idx = idx % len(self.unlabeled)

            unlabeled_data = self.unlabeled[unlabeled_idx]
            labeled_data = self.labeled[labeled_idx]

            return {
                **labeled_data,
                'unlabeled_img': unlabeled_data['img'],
                'unlabeled_gt_semantic_seg': unlabeled_data['gt_semantic_seg'],
                'unlabeled_img_metas': unlabeled_data['img_metas']
            }
    def __len__(self):
        return len(self.unlabeled)
        
