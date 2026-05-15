"""
NYU Depth V2 evaluation on the 654-image test split.

Usage:
  python evaluate.py --mat_file ~/nyu_depth/nyu_depth_v2_labeled.mat \
                     --checkpoint checkpoints/epoch_30.pth
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from data.nyu_dataset import NYUDepthDataset
from models.encoder import ResNetEncoder
from models.depth_decoder import DepthDecoder
from utils.geometry import disp_to_depth
from utils.metrics import compute_depth_errors, METRIC_NAMES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mat_file', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--height', type=int, default=288)
    p.add_argument('--width', type=int, default=384)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device)

    encoder = ResNetEncoder(18, pretrained=False).to(device)
    decoder = DepthDecoder(encoder.num_ch_enc).to(device)
    encoder.load_state_dict(ckpt['encoder'])
    decoder.load_state_dict(ckpt['decoder'])
    encoder.eval(); decoder.eval()

    ds = NYUDepthDataset(args.mat_file, split='test',
                         height=args.height, width=args.width)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    print(f"Evaluating on {len(ds)} test images ...")

    errors = []

    with torch.no_grad():
        for imgs, depths in loader:
            imgs = imgs.to(device)

            with autocast():
                feats = encoder(imgs)
                disp = decoder(feats)

            disp_up = F.interpolate(disp, [args.height, args.width],
                                    mode='bilinear', align_corners=False)
            _, pred = disp_to_depth(disp_up)

            pred_np = pred[0, 0].cpu().numpy()
            gt_np = depths[0, 0].numpy()
            errors.append(compute_depth_errors(gt_np, pred_np))

    mean_errors = np.array(errors).mean(0)
    print("\n" + " | ".join(METRIC_NAMES))
    print(" | ".join(f"{v:.4f}" for v in mean_errors))


if __name__ == '__main__':
    main()
