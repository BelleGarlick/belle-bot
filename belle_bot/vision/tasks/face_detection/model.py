import torch
import torch.nn as nn


class EmbeddingFaceDetector(nn.Module):
    """
    YOLO-style anchor-free face detector operating on spatial embeddings of shape (B, C, H, W).
    """
    def __init__(self, hidden_dim: int = 256, num_anchors: int = 1):
        super().__init__()
        self.num_anchors = num_anchors
        # Each anchor predicts: [obj_logit, cx_offset, cy_offset, log_w, log_h]
        out_channels = num_anchors * 5

        self.head = nn.Sequential(
            nn.Conv2d(4, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1),
        )

    def forward(self, emb: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            emb: (B, C, H, W) spatial embeddings normalized to [0, 1] box coords.
        Returns:
            pred_obj:   (B, A, H, W) raw logits for face presence
            pred_boxes: (B, A, H, W, 4) predicted boxes in normalized [cx, cy, w, h] in [0, 1]
        """
        B, _, H, W = emb.shape
        raw = self.head(emb)  # (B, A*5, H, W)
        raw = raw.view(B, self.num_anchors, 5, H, W).permute(0, 1, 3, 4, 2)  # (B, A, H, W, 5)

        pred_obj = raw[..., 0]  # (B, A, H, W)

        # Grid coordinates in [0, 1]
        device = emb.device
        dtype = emb.dtype
        gy, gx = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij",
        )
        # Cell offsets in [0, 1] relative to full image width/height
        cell_cx = (gx + torch.sigmoid(raw[..., 1])) / W
        cell_cy = (gy + torch.sigmoid(raw[..., 2])) / H

        # Width & height in [0, 1] (clamped log-scale avoids exploding boxes early in training)
        w = torch.sigmoid(raw[..., 3].clamp(-6.0, 6.0))
        h = torch.sigmoid(raw[..., 4].clamp(-6.0, 6.0))

        pred_boxes = torch.stack([cell_cx, cell_cy, w, h], dim=-1)  # (B, A, H, W, 4)
        return {
            "pred_obj": pred_obj,
            "pred_boxes": pred_boxes,
        }
