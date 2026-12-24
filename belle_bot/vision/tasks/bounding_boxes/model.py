import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualCortexBoundingBoxModel(nn.Module):
    def __init__(self, latent_dim: int = 256, num_boxes: int = 300, num_classes: int = 80, query_dim: int = 16):
        super().__init__()
        self.num_boxes = num_boxes

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=8, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.norm1 = nn.LayerNorm([8, 32, 32])

        self.conv2 = nn.Conv2d(in_channels=8, out_channels=12, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.norm2 = nn.LayerNorm([12, 16, 16])

        self.conv3 = nn.Conv2d(in_channels=12, out_channels=16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.norm3 = nn.LayerNorm([16, 8, 8])

        self.latent = nn.Linear(1024, latent_dim)

        # Project 1024 latent state -> 300 distinct box query representations
        self.query_proj = nn.Linear(latent_dim, num_boxes * query_dim)
        self.dropout = nn.Dropout(p=0.2)
        self.norm = nn.LayerNorm(query_dim)

        # Shared heads applied identically across all 300 queries
        self.box_head = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, 4)
        )
        self.obj_head = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, 1)
        )
        self.cls_head = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        x = self.conv1(x)
        x = F.gelu(x)
        x = self.norm1(x)

        x = self.conv2(x)
        x = F.gelu(x)
        x = self.norm2(x)

        x = self.conv3(x)
        x = F.gelu(x)
        x = self.norm3(x)

        x = x.reshape((B, -1))

        x = self.latent(x)
        x = F.gelu(x)
        x = self.dropout(x)

        # [B, latent_dim] -> [B, 300, query_dim]
        queries = self.norm(self.query_proj(x).reshape(B, self.num_boxes, -1))

        # Shared projections across dimension -1
        boxes = torch.sigmoid(self.box_head(queries))  # Coordinates strictly in [0, 1]
        obj_logits = self.obj_head(queries)  # Un-normalized logits
        cls_logits = self.cls_head(queries)  # Un-normalized logits

        # [B, 300, 4 + 1 + num_classes]
        return torch.cat([boxes, obj_logits, cls_logits], dim=-1)
