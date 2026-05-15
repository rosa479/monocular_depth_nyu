import torch
import torch.nn as nn


class EdgeAwareSmoothness(nn.Module):
    """
    Depth smoothness loss weighted by image gradients.
    At image edges (high gradient), depth discontinuities are allowed.
    At smooth regions, depth should vary smoothly.
    """
    def forward(self, disp, img):
        # mean-normalise disparity
        mean_disp = disp.mean(2, keepdim=True).mean(3, keepdim=True)
        norm_disp = disp / (mean_disp + 1e-7)

        grad_disp_x = (norm_disp[:, :, :, :-1] - norm_disp[:, :, :, 1:]).abs()
        grad_disp_y = (norm_disp[:, :, :-1, :] - norm_disp[:, :, 1:, :]).abs()

        grad_img_x = (img[:, :, :, :-1] - img[:, :, :, 1:]).abs().mean(1, keepdim=True)
        grad_img_y = (img[:, :, :-1, :] - img[:, :, 1:, :]).abs().mean(1, keepdim=True)

        loss_x = grad_disp_x * torch.exp(-grad_img_x)
        loss_y = grad_disp_y * torch.exp(-grad_img_y)

        return loss_x.mean() + loss_y.mean()
