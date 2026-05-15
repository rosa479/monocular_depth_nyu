import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torch.nn.functional as F

from data.nyu_dataset import NYUDepthDataset
from models.encoder import ResNetEncoder
from models.depth_decoder import DepthDecoder
from losses.silog import SILogLoss
from losses.smoothness import EdgeAwareSmoothness
from utils.geometry import disp_to_depth


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mat_file', required=True, help='Path to nyu_depth_v2_labeled.mat')
    p.add_argument('--height', type=int, default=288)
    p.add_argument('--width', type=int, default=384)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--lambda_smooth', type=float, default=0.1)
    p.add_argument('--save_dir', default='checkpoints')
    p.add_argument('--log_freq', type=int, default=20)
    p.add_argument('--num_workers', type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Device: {device}")

    train_ds = NYUDepthDataset(args.mat_file, split='train',
                               height=args.height, width=args.width)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, drop_last=True)

    encoder = ResNetEncoder(18, pretrained=True).to(device)
    decoder = DepthDecoder(encoder.num_ch_enc).to(device)

    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    scaler = GradScaler()

    silog = SILogLoss()
    smooth_loss = EdgeAwareSmoothness()

    for epoch in range(args.epochs):
        encoder.train(); decoder.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, (imgs, depths) in enumerate(train_loader):
            imgs = imgs.to(device)
            depths = depths.to(device)

            with autocast():
                feats = encoder(imgs)
                disp = decoder(feats)

                disp_up = F.interpolate(disp, [args.height, args.width],
                                        mode='bilinear', align_corners=False)
                _, pred_depth = disp_to_depth(disp_up)

                l_depth = silog(pred_depth, depths)
                l_smooth = smooth_loss(disp_up, imgs)
                total_loss = l_depth + args.lambda_smooth * l_smooth

            optimizer.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += total_loss.item()

            if step % args.log_freq == 0:
                print(f"Epoch {epoch+1}/{args.epochs} | "
                      f"Step {step}/{len(train_loader)} | "
                      f"Loss: {total_loss.item():.4f} | "
                      f"{time.time()-t0:.1f}s")

        scheduler.step()
        avg = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} done | Avg loss: {avg:.4f}")

        torch.save({
            'epoch': epoch + 1,
            'encoder': encoder.state_dict(),
            'decoder': decoder.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, os.path.join(args.save_dir, 'latest.pth'))


if __name__ == '__main__':
    main()
