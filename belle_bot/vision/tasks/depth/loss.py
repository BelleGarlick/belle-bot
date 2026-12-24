import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialGradientLoss(nn.Module):
    """Calculates image gradient differences to sharply penalize blur on edges."""

    def forward(self, pred, target):
        pred_grad_x = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
        pred_grad_y = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])

        target_grad_x = torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:])
        target_grad_y = torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :])

        loss_x = F.l1_loss(pred_grad_x, target_grad_x)
        loss_y = F.l1_loss(pred_grad_y, target_grad_y)
        return loss_x + loss_y


class OptimizedVaeLoss(nn.Module):
    def __init__(self, grad_weight=0.5):
        super().__init__()
        self.gradient_loss = SpatialGradientLoss()
        self.grad_weight = grad_weight

    def forward(self, recon_x, y):
    # def forward(self, recon_x, mu, logvar, y):
        recon_x = recon_x.contiguous()
        y = y.contiguous()
        recon_depth = recon_x
        depth = y

        depth_loss_mask = (depth > 0.005).float()
        depth_loss = F.l1_loss(recon_depth * depth_loss_mask, depth * depth_loss_mask, reduction='sum')
        depth_loss = depth_loss / (depth_loss_mask.sum() + 1e-8)

        # Image Edge Sharpening Loss
        edge_loss = self.gradient_loss(recon_depth, depth)

        # KL Annealing: start at 0, increase to 1
        # logvar_clamped = logvar.clamp(-20, 20)
        # kl_loss = -0.5 * torch.mean(1 + logvar_clamped - mu.pow(2) - logvar_clamped.exp())
        # kl_beta = percentage_complete * config.kl_annealing
        kl_beta = 0.00001
        # kl_loss = kl_loss * kl_beta

        total_loss = (
                depth_loss
                # + kl_loss
                + (self.grad_weight * edge_loss)
        )

        return {
            "loss": total_loss,
            # "loss_kl": kl_loss.detach(),
            "loss_depth": depth_loss.detach()
        }
