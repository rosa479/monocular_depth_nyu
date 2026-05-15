import torch
import torch.nn as nn


class SILogLoss(nn.Module):
    """
    Scale-Invariant Logarithmic loss (Eigen et al., 2014).
    Better than L1/L2/berHu for depth — invariant to global scale shifts.
    Used by BTS, AdaBins, DepthFormer, and most SOTA depth models.

    L = sqrt( mean(d_i^2) - λ * mean(d_i)^2 )
    where d_i = log(pred_i) - log(gt_i), λ=0.85
    """
    def __init__(self, lam=0.85):
        super().__init__()
        self.lam = lam

    def forward(self, pred, target, mask=None):
        # always compute in float32 — fp16 log is numerically unstable
        pred, target = pred.float(), target.float()
        if mask is None:
            mask = target > 0
        p = pred[mask].clamp(min=1e-3)
        t = target[mask].clamp(min=1e-3)
        d = torch.log(p) - torch.log(t)
        # clamp inside sqrt to prevent negative due to fp rounding
        variance_term = (d ** 2).mean() - self.lam * d.mean() ** 2
        return torch.sqrt(variance_term.clamp(min=1e-8))
