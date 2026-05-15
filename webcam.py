"""
Real-time monocular depth estimation from webcam.

Usage:
  python webcam.py --checkpoint checkpoints/epoch_20.pth
  python webcam.py --checkpoint checkpoints/epoch_20.pth --camera 0 --save_video out.avi
"""

import argparse
import time

import cv2
import numpy as np
import torch
import torchvision.transforms as T

from models.encoder import ResNetEncoder
from models.depth_decoder import DepthDecoder
from utils.geometry import disp_to_depth


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--height', type=int, default=192)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--save_video', default=None, help='Path to save output .avi')
    return p.parse_args()


def load_models(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location=device)
    encoder = ResNetEncoder(18, pretrained=False).to(device)
    decoder = DepthDecoder(encoder.num_ch_enc).to(device)
    encoder.load_state_dict(ckpt['encoder'])
    decoder.load_state_dict(ckpt['decoder'])
    encoder.eval()
    decoder.eval()
    return encoder, decoder


def colorize_depth(disp_np):
    """Convert disparity (H, W) float to BGR uint8 colormap."""
    norm = (disp_np - disp_np.min()) / (disp_np.max() - disp_np.min() + 1e-7)
    colored = (cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA))
    return colored


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on {device}")

    encoder, decoder = load_models(args.checkpoint, device)

    resize = T.Resize((args.height, args.width), interpolation=T.InterpolationMode.BILINEAR)
    to_tensor = T.ToTensor()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")

    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera: {cam_w}x{cam_h}. Press 'q' to quit, 's' to save frame.")

    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(args.save_video, fourcc, 20, (cam_w * 2, cam_h))

    fps_buf = []

    with torch.no_grad():
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            # preprocess: BGR→RGB, resize, normalise
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = T.functional.to_pil_image(rgb)
            x = to_tensor(resize(pil_img)).unsqueeze(0).to(device)

            # inference
            with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                feats = encoder(x)
                disp = decoder(feats)

            disp = disp[0, 0].cpu().numpy()
            depth_color = colorize_depth(disp)
            depth_color = cv2.resize(depth_color, (cam_w, cam_h))

            # FPS
            fps_buf.append(1.0 / (time.perf_counter() - t0 + 1e-7))
            if len(fps_buf) > 30:
                fps_buf.pop(0)
            fps = np.mean(fps_buf)

            # overlay FPS + label
            cv2.putText(frame, f"RGB", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(depth_color, f"Depth  {fps:.1f} FPS", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            display = np.hstack([frame, depth_color])
            cv2.imshow("Monocular Depth Estimation", display)

            if writer:
                writer.write(display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                fname = f"snapshot_{int(time.time())}.png"
                cv2.imwrite(fname, display)
                print(f"Saved {fname}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
