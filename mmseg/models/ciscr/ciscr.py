# ---------------------------------------------------------------
# Copyright (c) 2021-2022 ETH Zurich, Lukas Hoyer. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ---------------------------------------------------------------

# The ema model update and the domain-mixing are based on:
# https://github.com/vikolss/DACS
# Copyright (c) 2020 vikolss. Licensed under the MIT License.
# A copy of the license is available at resources/license_dacs

import math
import os
import random
from copy import deepcopy

import mmcv
import numpy as np
import torch
from matplotlib import pyplot as plt
from timm.models.layers import DropPath
from torch.nn.modules.dropout import _DropoutNd
from torch.nn import functional as F

from mmseg.core import add_prefix
from mmseg.models import CISCR, build_segmentor
from mmseg.models.ciscr.base_ciscr import BaseCISCR, get_module
from mmseg.models.ciscr.core import Weighted_GAP
from mmseg.models.utils.dacs_transforms import (denorm, get_class_masks,
                                                get_mean_std, strong_transform)
from mmseg.models.utils.visualization import subplotimg
from mmseg.utils.utils import downscale_label_ratio

from mmseg.models.losses.cross_entropy_loss import binary_cross_entropy

def _params_equal(ema_model, model):
    for ema_param, param in zip(ema_model.named_parameters(),
                                model.named_parameters()):
        if not torch.equal(ema_param[1].data, param[1].data):
            # print("Difference in", ema_param[0])
            return False
    return True


def calc_grad_magnitude(grads, norm_type=2.0):
    norm_type = float(norm_type)
    if norm_type == math.inf:
        norm = max(p.abs().max() for p in grads)
    else:
        norm = torch.norm(
            torch.stack([torch.norm(p, norm_type) for p in grads]), norm_type)

    return norm

def consistency_loss(feat1, map1, mask1, feat2, map2, mask2):
    vec2 = Weighted_GAP(feat2, map2)
    simi_map1 = F.cosine_similarity(feat1, vec2)
    simi_map1 = F.interpolate(simi_map1.unsqueeze(1), size=map1.size()[-2:], mode='bilinear')
    simi_map1 = simi_map1.view(map1.size())

    vec1 = Weighted_GAP(feat1, map1)
    simi_map2 = F.cosine_similarity(feat2, vec1)
    simi_map2 = F.interpolate(simi_map2.unsqueeze(1), size=map2.size()[-2:], mode='bilinear')
    simi_map2 = simi_map2.view(map1.size())

    loss1 = binary_cross_entropy(simi_map1, map1.float())
    loss2 = binary_cross_entropy(simi_map2, map2.float())
    loss = loss1 + loss2
    return loss

    


@CISCR.register_module()
class CISCR_Runner(BaseCISCR):

    def __init__(self, **cfg):
        super(CISCR_Runner, self).__init__(**cfg)
        self.local_iter = 0
        self.max_iters = 30000
        self.alpha = cfg['alpha']
        self.stage = 'labeled'

        self.blur = cfg['blur']
        self.color_jitter_s = cfg['color_jitter_strength']
        self.color_jitter_p = cfg['color_jitter_probability']

        self.teacher_model = build_segmentor(deepcopy(cfg['model']))

    def get_simi_map(self, feat1, map1, mask1, feat2, map2, mask2):
        vec2 = Weighted_GAP(feat2, map2)
        simi_map1 = F.cosine_similarity(feat1, vec2)
        simi_map1 = F.interpolate(simi_map1.unsqueeze(1), size=map1.size()[-2:], mode='bilinear')
        simi_map1 = simi_map1.view(map1.size())
        
        return simi_map1


    def get_teacher_model(self):
        return get_module(self.teacher_model)

    def train_step(self, data_batch, optimizer, **kwargs):
        """The iteration step during training.

        This method defines an iteration step during training, except for the
        back propagation and optimizer updating, which are done in an optimizer
        hook. Note that in some complicated cases or models, the whole process
        including back propagation and optimizer updating is also defined in
        this method, such as GAN.

        Args:
            data (dict): The output of dataloader.
            optimizer (:obj:`torch.optim.Optimizer` | dict): The optimizer of
                runner is passed to ``train_step()``. This argument is unused
                and reserved.

        Returns:
            dict: It should contain at least 3 keys: ``loss``, ``log_vars``,
                ``num_samples``.
                ``loss`` is a tensor for back propagation, which can be a
                weighted sum of multiple losses.
                ``log_vars`` contains all the variables to be sent to the
                logger.
                ``num_samples`` indicates the batch size (when the model is
                DDP, it means the batch size on each GPU), which is used for
                averaging the logs.
        """

        optimizer.zero_grad()
        log_vars = self(**data_batch)
        optimizer.step()

        log_vars.pop('loss', None)  # remove the unnecessary 'loss'
        outputs = dict(
            log_vars=log_vars, num_samples=len(data_batch['img_metas']))
        return outputs

    def forward_labeled(self, img, img_metas, gt_semantic_seg, unlabeled_img, unlabeled_gt_semantic_seg, unlabeled_img_metas, labeled_map, unlabeled_map):
        log_vars = {}
        clean_losses = self.get_model().forward_train(
            img, img_metas, gt_semantic_seg, return_feat=True)
        labeled_feat = clean_losses.pop('features')
        clean_loss, clean_log_vars = self._parse_losses(clean_losses)
        log_vars.update(clean_log_vars)
        # Defer backward until consistency loss is computed to avoid
        # freeing intermediate activations needed for later gradients.

        pair_feat = self.get_model().forward_feat(
            unlabeled_img, unlabeled_img_metas)

        con_loss = consistency_loss(labeled_feat, labeled_map, gt_semantic_seg, pair_feat, unlabeled_map, unlabeled_gt_semantic_seg)
        log_vars['consistency_loss'] = con_loss.item()
        # Backward once for all components to avoid "backward through the
        # graph a second time" error when intermediates were freed.
        total_loss = clean_loss + con_loss
        total_loss.backward()

        return log_vars

    def forward_train(self, img, img_metas, gt_semantic_seg, unlabeled_img, unlabeled_gt_semantic_seg, unlabeled_img_metas, labeled_map, unlabeled_map):
        """Forward function for training.

        Args:
            img (Tensor): Input images.
            img_metas (list[dict]): List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:Collect`.
            gt_semantic_seg (Tensor): Semantic segmentation masks
                used if the architecture supports semantic segmentation task.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """


        if self.stage == 'labeled':
            return self.forward_labeled(img, img_metas, gt_semantic_seg, unlabeled_img, unlabeled_gt_semantic_seg, unlabeled_img_metas, labeled_map, unlabeled_map)
        
        log_vars = {}
        batch_size = img.shape[0]
        dev = img.device

        means, stds = get_mean_std(img_metas, dev)
        strong_parameters = {
            'mix': None,
            'color_jitter': random.uniform(0, 1),
            'color_jitter_s': self.color_jitter_s,
            'color_jitter_p': self.color_jitter_p,
            'blur': random.uniform(0, 1) if self.blur else 0,
            'mean': means[0].unsqueeze(0),  # assume same normalization
            'std': stds[0].unsqueeze(0)
        }

        # Train on source images
        clean_losses = self.get_model().forward_train(
            img, img_metas, gt_semantic_seg, return_feat=True)
        labeled_feat = clean_losses.pop('features')
        clean_loss, clean_log_vars = self._parse_losses(clean_losses)
        log_vars.update(clean_log_vars)
        clean_loss.backward()

        with torch.no_grad():
            # Generate pseudo-label
            for m in self.get_teacher_model().modules():
                if isinstance(m, _DropoutNd):
                    m.training = False
                if isinstance(m, DropPath):
                    m.training = False
            unlabeled_feat = self.get_teacher_model().forward_feat(
                unlabeled_img, unlabeled_img_metas)
            unlabeled_weight = self.get_simi_map(
                unlabeled_feat, unlabeled_map, unlabeled_gt_semantic_seg, labeled_feat, labeled_map, gt_semantic_seg
            )
        mixed_img = torch.zeros_like(unlabeled_img)


        for i in range(batch_size):
            mixed_img[i], _ = strong_transform(
                strong_parameters,
                data=(unlabeled_img[i]),
            )

        # Train on mixed images
        mix_losses = self.get_model().forward_train(
            mixed_img, img_metas, unlabeled_gt_semantic_seg, unlabeled_weight, return_feat=False)
        # mix_losses.pop('features')
        mix_losses = add_prefix(mix_losses, 'mix')
        mix_loss, mix_log_vars = self._parse_losses(mix_losses)
        log_vars.update(mix_log_vars)
        mix_loss.backward()

        # if self.local_iter % self.debug_img_interval == 0:
        #     out_dir = os.path.join(self.train_cfg['work_dir'],
        #                            'class_mix_debug')
        #     os.makedirs(out_dir, exist_ok=True)
        #     vis_img = torch.clamp(denorm(img, means, stds), 0, 1)
        #     vis_trg_img = torch.clamp(denorm(target_img, means, stds), 0, 1)
        #     vis_mixed_img = torch.clamp(denorm(mixed_img, means, stds), 0, 1)
        #     for j in range(batch_size):
        #         rows, cols = 2, 5
        #         fig, axs = plt.subplots(
        #             rows,
        #             cols,
        #             figsize=(3 * cols, 3 * rows),
        #             gridspec_kw={
        #                 'hspace': 0.1,
        #                 'wspace': 0,
        #                 'top': 0.95,
        #                 'bottom': 0,
        #                 'right': 1,
        #                 'left': 0
        #             },
        #         )
        #         subplotimg(axs[0][0], vis_img[j], 'Source Image')
        #         subplotimg(axs[1][0], vis_trg_img[j], 'Target Image')
        #         subplotimg(
        #             axs[0][1],
        #             gt_semantic_seg[j],
        #             'Source Seg GT',
        #             cmap='cityscapes')
        #         subplotimg(
        #             axs[1][1],
        #             pseudo_label[j],
        #             'Target Seg (Pseudo) GT',
        #             cmap='cityscapes')
        #         subplotimg(axs[0][2], vis_mixed_img[j], 'Mixed Image')
        #         subplotimg(
        #             axs[1][2], mix_masks[j][0], 'Domain Mask', cmap='gray')
        #         # subplotimg(axs[0][3], pred_u_s[j], "Seg Pred",
        #         #            cmap="cityscapes")
        #         subplotimg(
        #             axs[1][3], mixed_lbl[j], 'Seg Targ', cmap='cityscapes')
        #         subplotimg(
        #             axs[0][3], pseudo_weight[j], 'Pseudo W.', vmin=0, vmax=1)
        #         if self.debug_fdist_mask is not None:
        #             subplotimg(
        #                 axs[0][4],
        #                 self.debug_fdist_mask[j][0],
        #                 'FDist Mask',
        #                 cmap='gray')
        #         if self.debug_gt_rescale is not None:
        #             subplotimg(
        #                 axs[1][4],
        #                 self.debug_gt_rescale[j],
        #                 'Scaled GT',
        #                 cmap='cityscapes')
        #         for ax in axs.flat:
        #             ax.axis('off')
        #         plt.savefig(
        #             os.path.join(out_dir,
        #                          f'{(self.local_iter + 1):06d}_{j}.png'))
        #         plt.close()
        self.local_iter += 1

        return log_vars
