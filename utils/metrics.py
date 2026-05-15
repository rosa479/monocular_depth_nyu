import numpy as np

MIN_DEPTH = 1e-3
MAX_DEPTH = 10.0


def compute_depth_errors(gt, pred):
    mask = (gt > MIN_DEPTH) & (gt < MAX_DEPTH)
    gt, pred = gt[mask], pred[mask]
    pred = np.clip(pred, MIN_DEPTH, MAX_DEPTH)

    thresh = np.maximum(gt / pred, pred / gt)
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()

    rmse     = np.sqrt(((gt - pred) ** 2).mean())
    rmse_log = np.sqrt(((np.log(gt) - np.log(pred)) ** 2).mean())
    abs_rel  = np.mean(np.abs(gt - pred) / gt)
    sq_rel   = np.mean(((gt - pred) ** 2) / gt)

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3


METRIC_NAMES = ["AbsRel", "SqRel", "RMSE", "RMSElog", "d<1.25", "d<1.25^2", "d<1.25^3"]
