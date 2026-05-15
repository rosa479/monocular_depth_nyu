"""
Export trained depth model to ONNX fp32 (browser-compatible).
Dynamic int8 quantization uses ConvInteger ops unsupported by onnxruntime-web WASM.

Usage:
  python export_onnx.py --checkpoint checkpoints_v2_baseline/latest.pth
"""

import argparse
import os
import torch
import torch.nn as nn

from models.encoder import ResNetEncoder
from models.depth_decoder import DepthDecoder


class DepthModel(nn.Module):
    """Fused encoder+decoder for single-pass ONNX export."""
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x):
        feats = self.encoder(x)
        return self.decoder(feats)  # disparity (B, 1, H, W)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints_v2_baseline/latest.pth')
    p.add_argument('--height', type=int, default=288)
    p.add_argument('--width', type=int, default=384)
    p.add_argument('--out_dir', default='docs')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, 'model.onnx')

    ckpt = torch.load(args.checkpoint, map_location='cpu')

    encoder = ResNetEncoder(18, pretrained=False)
    decoder = DepthDecoder(encoder.num_ch_enc)
    encoder.load_state_dict(ckpt['encoder'])
    decoder.load_state_dict(ckpt['decoder'])

    model = DepthModel(encoder, decoder).eval()
    dummy = torch.zeros(1, 3, args.height, args.width)

    print("Exporting to ONNX fp32 ...")
    torch.onnx.export(
        model, dummy, out_path,
        input_names=['image'],
        output_names=['disparity'],
        dynamic_axes={'image': {0: 'batch'}, 'disparity': {0: 'batch'}},
        opset_version=13,
        do_constant_folding=True,
    )

    # simplify graph
    try:
        import onnxsim, onnx
        model_onnx = onnx.load(out_path)
        model_simplified, ok = onnxsim.simplify(model_onnx)
        if ok:
            onnx.save(model_simplified, out_path)
            print("Graph simplified.")
    except Exception as e:
        print(f"Simplification skipped: {e}")

    size = os.path.getsize(out_path) / 1e6
    print(f"Saved: {out_path} ({size:.1f} MB)")


if __name__ == '__main__':
    main()
