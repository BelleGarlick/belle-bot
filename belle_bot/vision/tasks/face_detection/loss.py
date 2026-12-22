import math

import torch
from torch import nn
import torch.nn.functional as F


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def ciou_loss(pred_boxes: torch.Tensor, target_boxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Complete IoU loss for boxes in [cx, cy, w, h] format.
    Returns per-box loss of shape (...).
    """
    p_xyxy = cxcywh_to_xyxy(pred_boxes)
    t_xyxy = cxcywh_to_xyxy(target_boxes)

    # Intersection
    inter_x1 = torch.maximum(p_xyxy[..., 0], t_xyxy[..., 0])
    inter_y1 = torch.maximum(p_xyxy[..., 1], t_xyxy[..., 1])
    inter_x2 = torch.minimum(p_xyxy[..., 2], t_xyxy[..., 2])
    inter_y2 = torch.minimum(p_xyxy[..., 3], t_xyxy[..., 3])
    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    # Areas & Union
    p_w = pred_boxes[..., 2].clamp(min=eps)
    p_h = pred_boxes[..., 3].clamp(min=eps)
    t_w = target_boxes[..., 2].clamp(min=eps)
    t_h = target_boxes[..., 3].clamp(min=eps)

    p_area = p_w * p_h
    t_area = t_w * t_h
    union_area = (p_area + t_area - inter_area).clamp(min=eps)
    iou = inter_area / union_area

    # Enclosing box diagonal squared
    enc_x1 = torch.minimum(p_xyxy[..., 0], t_xyxy[..., 0])
    enc_y1 = torch.minimum(p_xyxy[..., 1], t_xyxy[..., 1])
    enc_x2 = torch.maximum(p_xyxy[..., 2], t_xyxy[..., 2])
    enc_y2 = torch.maximum(p_xyxy[..., 3], t_xyxy[..., 3])
    c2 = ((enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2).clamp(min=eps)

    # Center distance squared
    rho2 = (pred_boxes[..., 0] - target_boxes[..., 0]) ** 2 + (pred_boxes[..., 1] - target_boxes[..., 1]) ** 2

    # Aspect ratio consistency
    v = (4.0 / (math.pi ** 2)) * (torch.atan(t_w / t_h) - torch.atan(p_w / p_h)) ** 2
    with torch.no_grad():
        alpha = v / ((1.0 - iou) + v + eps)

    ciou = iou - (rho2 / c2) - alpha * v
    return 1.0 - ciou


class YoloFaceLoss(nn.Module):
    def __init__(self, lambda_box: float = 5.0, lambda_l1: float = 1.0, lambda_noobj: float = 0.5):
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_l1 = lambda_l1
        self.lambda_noobj = lambda_noobj
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        pred_obj: torch.Tensor,     # (B, 1, H, W)
        pred_boxes: torch.Tensor,   # (B, 1, H, W, 4)
        gt_boxes_list: list[torch.Tensor],  # list of (N_i, 4) in [cx, cy, w, h] in [0, 1]
    ) -> dict[str, torch.Tensor]:
        B, A, H, W = pred_obj.shape
        device = pred_obj.device
        dtype = pred_obj.dtype

        obj_target = torch.zeros_like(pred_obj)
        box_target = torch.zeros_like(pred_boxes)
        pos_mask = torch.zeros((B, A, H, W), device=device, dtype=torch.bool)

        for b in range(B):
            boxes = gt_boxes_list[b]
            if boxes is None or len(boxes) == 0:
                continue
            boxes = boxes.to(device=device, dtype=dtype)
            for box in boxes:
                cx, cy, w, h = box
                col = min(max(int((cx * W).item()), 0), W - 1)
                row = min(max(int((cy * H).item()), 0), H - 1)
                # Anchor 0 assigned to responsible grid cell
                pos_mask[b, 0, row, col] = True
                obj_target[b, 0, row, col] = 1.0
                box_target[b, 0, row, col] = box

        # Objectness loss with downweighted background cells
        bce_map = self.bce(pred_obj, obj_target)
        obj_weight = torch.where(pos_mask, torch.ones_like(bce_map), torch.full_like(bce_map, self.lambda_noobj))
        loss_obj = (bce_map * obj_weight).mean()

        if pos_mask.any():
            p_pos = pred_boxes[pos_mask]
            t_pos = box_target[pos_mask]
            loss_ciou = ciou_loss(p_pos, t_pos).mean()
            loss_l1 = F.smooth_l1_loss(p_pos, t_pos, beta=0.05).mean()
        else:
            loss_ciou = torch.tensor(0.0, device=device, dtype=dtype)
            loss_l1 = torch.tensor(0.0, device=device, dtype=dtype)

        total_loss = loss_obj + self.lambda_box * loss_ciou + self.lambda_l1 * loss_l1

        return {
            "loss": total_loss,
            "loss_obj": loss_obj.detach(),
            "loss_ciou": loss_ciou.detach(),
            "loss_l1": loss_l1.detach(),
        }
