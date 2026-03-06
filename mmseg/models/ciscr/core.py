import numpy as np
import os.path as osp
import torch
from tqdm import tqdm
import torch.nn.functional as F

from mmseg.utils import get_root_logger
from mmcv.utils import print_log

def Weighted_GAP(supp_feat, mask):
    if not torch.is_floating_point(mask):
        mask = mask.float()
    if len(mask.size()) != 4:
        mask = mask.unsqueeze(1).float()
    if supp_feat.size() != mask.size():
        supp_feat = F.interpolate(supp_feat, size=mask.size()[-2:], mode='bilinear')

    supp_feat = supp_feat * mask
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    area = F.avg_pool2d(mask, (supp_feat.size()[2], supp_feat.size()[3])) * feat_h * feat_w + 0.0005
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=supp_feat.shape[-2:]) * feat_h * feat_w / area
    # print(f"Weighted_GAP: supp_feat size {supp_feat.size()}, mask size {mask.size()}, area size {area.size()}")
    return supp_feat

def CISCSelector(cfg, model, labeled_dataloader, labeled_val_dataloader, unlabeled_dataloader):

    query_id_path = cfg.data.train.ciscr_sampling.query_id_path
    save_unlabeled_path = cfg.data.train.ciscr_sampling.unlabeled_id_path
    
    num_classes = len(model.CLASSES)
    model.eval()
    model = model.cuda()

    vecs_all = None 
    num = torch.zeros((num_classes)).cuda()
    print_log("Calculating Class Anchors (Adaptive Mode)...", logger=get_root_logger())
    with torch.no_grad():
        for i, data in enumerate(tqdm(labeled_dataloader)):
            # print(data)
            imgs = data['img'].data[0].cuda()
            # print(imgs)
            masks = data['gt_semantic_seg'].data[0].cuda() 
            feat = model.forward_feat(imgs, None)  
            # print(feat.size())

            if vecs_all is None:
                feat_dim = feat.size(1) # Lấy channel dimension (C)
                print(f"-> Detected Feature Dimension: {feat_dim}")
                vecs_all = torch.zeros((num_classes, feat_dim)).cuda()

            for index in range(num_classes):
                mask_cp = masks.clone()
                mask_cp[masks == index] = 1
                mask_cp[masks != index] = 0
                vec = Weighted_GAP(feat, mask_cp).view(-1)
                vecs_all[index, :] += vec.cuda()
                num[index] += 1
    # mean
    vecs_all = vecs_all / num.view(-1, 1)


    """
    CISC-based select labeled images for query
    """
    print("Selecting Labeled Images for Query...")
    for index in range(num_classes):
        anchor = vecs_all[index]
        save_labeled_path = osp.join(query_id_path, str(index) + '.txt') 

        id_to_reliability = []
        with torch.no_grad():
            for i, data in enumerate(tqdm(labeled_val_dataloader)):
                img = data['img'][0].cuda()
                mask = data['gt_semantic_seg'][0].cuda()
                img_metas = data['img_metas'][0].data
                id = img_metas[0][0]['ori_filename']
                if index in list(np.unique(mask.cpu().numpy)):
                    break

                feat = model.forward_feat(img, None)
                n, c, _, _ = feat.size()
                mask_cp = mask.clone()
                mask_cp[mask == index] = 1
                mask_cp[mask != index] = 0

                simi = F.cosine_similarity(feat, anchor.view(n, c, 1, 1))
                simi = F.interpolate(simi.unsqueeze(1), size=mask.size()[-2:], mode='bilinear').view(mask.size())
                bce_loss = F.binary_cross_entropy(simi, mask_cp.float(), reduction='none')
                loss = bce_loss[mask != 255].mean()

                reliability = loss
                # tbar.set_description('reliability: %.3f' % reliability)
                id_to_reliability.append((id, reliability))
        id_to_reliability.sort(key=lambda elem: elem[1], reverse=False)
        """
        save labeled images txt for every class
        """
        print_log(f"Saving selected labeled images for class {index} to {save_labeled_path}...", logger=get_root_logger())
        with open(save_labeled_path, 'w') as f:
            for elem in id_to_reliability[:len(id_to_reliability) // 2]:
                f.write(elem[0] + '\n')
        print((id_to_reliability[len(id_to_reliability) // 2][1]).cpu().numpy())

    """
    CISC-based select reliable unlabeled images
    """
    print_log("Selecting Reliable Unlabeled Images...", logger=get_root_logger())
    
    id_to_reliability = []
    with torch.no_grad():
        for i, data in enumerate(tqdm(unlabeled_dataloader)):
            img = data['img'][0].cuda()
            mask = data['gt_semantic_seg'][0].cuda()
            img_metas = data['img_metas'][0].data
            id = img_metas[0][0]['ori_filename']
            mask_np = mask.cpu().numpy()
            feat = model.forward_feat(img, None)
            n, c, _, _ = feat.size()

            cls_set = list(np.unique(mask_np))
            cls_set.pop(cls_set.index(255)) if 255 in cls_set else None
            reliability = 0
            if len(cls_set) == 0:
                reliability = 1e16
            else:
                for cls in cls_set:
                    anchor = vecs_all[cls]
                    mask_cp = mask.clone()
                    mask_cp[mask == cls] = 1
                    mask_cp[mask != cls] = 0
                    simi = F.cosine_similarity(feat, anchor.view(n, c, 1, 1))
                    simi = F.interpolate(simi.unsqueeze(1), size=mask.size()[-2:], mode='bilinear').view(mask.size())
                    bce_loss = F.binary_cross_entropy(simi, mask_cp.float(), reduction='none')
                    loss = bce_loss[mask != 255].mean()
                    reliability += loss

            # tbar.set_description('reliability: %.3f' % reliability)
            id_to_reliability.append((id, reliability))
    id_to_reliability.sort(key=lambda elem: elem[1], reverse=False)

    """
    save unlabeled images txt
    """
    with open(save_unlabeled_path+'/reliable_ids.txt', 'w') as f:
        for elem in id_to_reliability[:len(id_to_reliability) // 2]:
            f.write(elem[0] + '\n')
    with open(save_unlabeled_path+'/unreliable_ids.txt', 'w') as f:
        for elem in id_to_reliability[len(id_to_reliability) // 2:]:
            f.write(elem[0] + '\n')

    # print((id_to_reliability[len(id_to_reliability) // 2][1]).cpu().numpy())

