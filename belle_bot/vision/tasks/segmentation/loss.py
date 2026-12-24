import torch
import torch.nn as nn
import torch.nn.functional as F


def multiclass_dice_loss(logits, targets, smooth=1e-6):
    num_classes = logits.shape[1]
    probs = F.softmax(logits, dim=1)

    # One-hot encode targets: [B, H, W] -> [B, C, H, W]
    targets_one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes).permute(0, 3, 1, 2).float()

    dims = (0, 2, 3)
    intersection = torch.sum(probs * targets_one_hot, dim=dims)
    cardinality = torch.sum(probs + targets_one_hot, dim=dims)
    dice_score = (2.0 * intersection + smooth) / (cardinality + smooth)
    return 1.0 - dice_score.mean()


class OptimizedVaeLoss(nn.Module):
    def __init__(self, dice_weight=1.0):
        super().__init__()
        self.dice_weight = dice_weight

    def forward(self, recon_x, y):
        recon_x = recon_x.contiguous()
        y = y.contiguous()
        ce_loss = F.cross_entropy(recon_x, y)
        dice_loss = multiclass_dice_loss(recon_x, y)
        loss = ce_loss + self.dice_weight * dice_loss

        target_labels = torch.argmax(recon_x, dim=1)
        accuracy = (target_labels == y).float().mean().item()

        return {
            "loss": loss,
            "ce_loss": ce_loss.item(),
            "dice_loss": dice_loss.item(),
            "accuracy": accuracy,
            "error": 1 - accuracy
        }
