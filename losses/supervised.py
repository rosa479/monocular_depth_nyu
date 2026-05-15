import torch
import torch.nn as nn


class BerHuLoss(nn.Module):
    """
    Reverse Huber (berHu) loss — standard for supervised depth estimation.
    Acts as L1 for small errors, L2 for large errors.
    Ari et al. (2012), widely used since Laina et al. (2016).
    """
    def forward(self, pred, target, mask=None):
        if mask is None:
            mask = target > 0
        diff = (pred - target).abs()[mask]
        c = 0.2 * diff.max().detach()
        loss = torch.where(diff <= c, diff, (diff ** 2 + c ** 2) / (2 * c + 1e-7))
        return loss.mean()
