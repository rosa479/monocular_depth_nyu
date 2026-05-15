import torch


def disp_to_depth(disp, min_depth=0.1, max_depth=10.0):
    min_disp = 1.0 / max_depth
    max_disp = 1.0 / min_depth
    scaled = min_disp + (max_disp - min_disp) * disp
    return 1.0 / scaled, scaled
