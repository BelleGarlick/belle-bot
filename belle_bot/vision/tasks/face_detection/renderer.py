import random

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from torchvision.ops import nms


def render_training_progress(
        model: torch.nn.Module,
        test_dl,
        device: torch.device,
        target_count=16,
        score_thresh=0.2,
        iou_thresh: float = 0.3,
):
    """
    Renders up to `target_count` samples in a dynamic grid layout.

    `train_samples` and `test_samples` are lists/deques of batch tensors.
    """
    with torch.no_grad():
        image_pairs = []
        for b_item in test_dl:
            x_np = b_item['rgb'].detach().cpu().numpy()
            b = len(x_np)

            batch_detection_y = model(b_item['latents'].to(device))
            pred_boxes = batch_detection_y['pred_boxes'].detach().cpu().reshape(b, -1, 4)
            pred_obj = torch.sigmoid(batch_detection_y['pred_obj']).detach().cpu().reshape(b, -1)

            for i in range(b):
                im = x_np[i]

                image_obj = pred_obj[i]
                image_boxes = pred_boxes[i]

                keep = image_obj >= score_thresh
                scores = image_obj[keep]
                boxes_xyxy_norm = cxcywh_to_xyxy(image_boxes[keep])

                # if there are no items then there's a 99% chance we drop it. this is to skip parts during training
                # where is unable to detect any faces which casues an infinite loop but we still want to render stuff
                if boxes_xyxy_norm.numel() == 0 and random.random() > 0.01:
                    continue

                # Scale to pixel coords for NMS, then draw
                img_h, img_w = im.shape[:2]
                scale = torch.tensor([img_w, img_h, img_w, img_h], device=boxes_xyxy_norm.device)
                boxes_px = boxes_xyxy_norm * scale

                nms_keep = nms(boxes_px, scores, iou_thresh)
                boxes_px = boxes_px[nms_keep]
                scores = scores[nms_keep]

                for (x1, y1, x2, y2), score in zip(boxes_px.tolist(), scores.tolist()):
                    im = cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 120), 2)
                    # label = f"face {score:.2f}"
                    # text_y = max(0.0, y1 - 14)
                    # draw.text((x1 + 2, text_y), label, fill="#00FF88", font=font)

                image_pairs.append(im)

            if len(image_pairs) >= target_count:
                break

        # Arrange into rows dynamically (up to 4 items per row)
        items_per_row = 4
        rows = []
        for r in range(0, target_count, items_per_row):
            row_items = image_pairs[r:r + items_per_row]
            if row_items:
                rows.append(np.hstack(row_items))

        grid = np.vstack(rows)

        plt.figure(figsize=(32, 8 * len(rows)))
        plt.title(f"Reconstructions - Left: RGB, Right: Depth | Top: Input, Bottom: Output")
        plt.imshow(np.clip(grid, 0, 255))
        plt.savefig(f"visualisation.png")
        #plt.show()
        plt.close()

        return grid


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """boxes: (..., 4) normalized [cx, cy, w, h] -> (..., 4) normalized [x1, y1, x2, y2]."""
    cx, cy, w, h = boxes.unbind(-1)
    x1 = (cx - 0.5 * w).clamp(0.0, 1.0)
    y1 = (cy - 0.5 * h).clamp(0.0, 1.0)
    x2 = (cx + 0.5 * w).clamp(0.0, 1.0)
    y2 = (cy + 0.5 * h).clamp(0.0, 1.0)
    return torch.stack([x1, y1, x2, y2], dim=-1)
