"""Actual Table XIX perturbations, with zero-fill translation and no wrap."""
import torch
import torch.nn.functional as F
from PIL import Image
from datasets.manifest import read_yolo
from models.defense import boxes_to_mask

CONDITIONS=['gt_box_proxy','predicted','empty','eroded_3','eroded_9','eroded_17',
            'dilated_3','dilated_9','dilated_17','shift_left_8','shift_left_16','shift_right_8','shift_right_16']


def patch_box_mask(record, size, device):
    """Rasterize the union of annotated patch boxes on the evaluation grid."""
    if 'patch_boxes_xyxy' not in record and not record.get('patch_labels'):
        return None
    with Image.open(record['image']) as image:
        width, height = image.size
    if 'patch_boxes_xyxy' in record:
        boxes = torch.tensor(record['patch_boxes_xyxy'], dtype=torch.float32).reshape(-1, 4)
    else:
        boxes = read_yolo(record['patch_labels'], (width, height), 1)
    boxes *= boxes.new_tensor([size[1] / width, size[0] / height] * 2)
    # Clip both ends so wholly out-of-frame boxes yield empty slices.
    boxes[:, 0::2].clamp_(0, size[1])
    boxes[:, 1::2].clamp_(0, size[0])
    return boxes_to_mask([{'boxes': boxes.to(device), 'scores': torch.ones(len(boxes), device=device)}], size)

def perturb_mask(mask,condition,gt_mask=None):
    if condition=='gt_box_proxy':
        if gt_mask is None:raise ValueError('GT proxy explicitly requires GT mask')
        return gt_mask.clone()
    if condition=='predicted':return mask.clone()
    if condition=='empty':return torch.zeros_like(mask)
    if condition.startswith(('eroded_','dilated_')):
        k=int(condition.split('_')[1])
        if condition.startswith('dilated_'):return F.max_pool2d(mask,k,1,k//2)
        # Zero-padded exterior for actual binary morphology.
        return -F.max_pool2d(F.pad(-mask,(k//2,)*4,value=0),k,1)
    side,n=condition.split('_')[1:];n=int(n)
    result=torch.zeros_like(mask)
    if n>=mask.shape[-1]:return result
    if side=='left':result[...,:-n]=mask[...,n:]
    elif side=='right':result[...,n:]=mask[...,:-n]
    else:raise ValueError(condition)
    return result
