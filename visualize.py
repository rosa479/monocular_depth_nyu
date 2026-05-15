"""
Visualise predicted depth maps on arbitrary images.

Usage:
  python visualize.py --checkpoint checkpoints/epoch_20.pth --image /path/to/img.png
  python visualize.py --checkpoint checkpoints/epoch_20.pth --folder /path/to/images/
"""

import argparse
import os
import numpy as np
import torch
import torchvision.transforms as T
import matplotlib.pyplot as plt
from PIL import Image
from torch.cuda.amp import autocast

from models.encoder import ResNetEncoder
from models.depth_decoder import DepthDecoder
from utils.geometry import disp_to_depth  # max_depth=10m for NYU


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--image', default=None)
    p.add_argument('--folder', default=None)
    p.add_argument('--height', type=int, default=192)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--out_dir', default='depth_outputs')
    return p.parse_args()


def load_models(checkpoint, device):
    encoder = ResNetEncoder(18, pretrained=False).to(device)
    decoder = DepthDecoder(encoder.num_ch_enc).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    encoder.load_state_dict(ckpt['depth_encoder'])
    decoder.load_state_dict(ckpt['depth_decoder'])
    encoder.eval(); decoder.eval()
    return encoder, decoder


@torch.no_grad()
def predict_depth(encoder, decoder, img_path, height, width, device):
    img = Image.open(img_path).convert('RGB')
    resize = T.Resize((height, width), interpolation=T.InterpolationMode.LANCZOS)
    to_tensor = T.ToTensor()
    x = to_tensor(resize(img)).unsqueeze(0).to(device)

    with autocast():
        feats = encoder(x)
        disp = decoder(feats)

    disp = disp[0, 0].cpu().numpy()
    _, depth = disp_to_depth(torch.tensor(disp))
    return img, disp, depth.numpy()


def save_vis(img, disp, depth, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    axes[0].imshow(img)
    axes[0].set_title('Input RGB'); axes[0].axis('off')
    axes[1].imshow(disp, cmap='magma')
    axes[1].set_title('Disparity (magma)'); axes[1].axis('off')
    axes[2].imshow(1.0 / (disp + 1e-7), cmap='plasma')
    axes[2].set_title('Depth (plasma)'); axes[2].axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    encoder, decoder = load_models(args.checkpoint, device)

    if args.image:
        paths = [args.image]
    elif args.folder:
        paths = [os.path.join(args.folder, f)
                 for f in sorted(os.listdir(args.folder))
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    else:
        print("Provide --image or --folder")
        return

    for path in paths:
        img, disp, depth = predict_depth(encoder, decoder, path, args.height, args.width, device)
        stem = os.path.splitext(os.path.basename(path))[0]
        save_vis(img, disp, depth, os.path.join(args.out_dir, f'{stem}_depth.png'))


if __name__ == '__main__':
    main()
