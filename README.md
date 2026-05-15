# Monocular Depth Estimation — NYU Depth V2

Supervised monocular depth estimation in raw PyTorch. Single RGB image → metric depth map. Trained on NYU Depth V2 (795 images).

**[Live browser demo →](https://rosa479.github.io/monocular_depth_nyu/)**

---

## Results

NYU Depth V2 test split (654 images), 50 epochs, single run:

| AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSElog ↓ | δ<1.25 ↑ | δ<1.25² ↑ | δ<1.25³ ↑ |
|----------|---------|--------|-----------|----------|-----------|-----------|
| 0.2004 | 0.2032 | 0.805 | 0.256 | 0.603 | 0.898 | 0.980 |

Loss: SILog (scale-invariant log, Eigen et al. 2014) + edge-aware smoothness.

---

## Architecture

```
Input (1×3×288×384)
    ↓
ResNet-18 Encoder (ImageNet pretrained, ~11M params)
    ↓  5 feature maps
U-Net Depth Decoder
    ↓
Output: disparity map (1×1×288×384)
```

---

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Requires Python 3.12 (PyTorch wheels not yet available for 3.13+).

---

## Training

Download [NYU Depth V2 labeled](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) (`nyu_depth_v2_labeled.mat`, ~2.8 GB).

```bash
python train.py --mat_file /path/to/nyu_depth_v2_labeled.mat --save_dir checkpoints
```

Default: 50 epochs, batch 8, AdamW lr=1e-4, CosineAnnealingLR, fp16 mixed precision. ~6h on RTX 3050 6GB.

---

## Evaluation

```bash
python evaluate.py --mat_file /path/to/nyu_depth_v2_labeled.mat --checkpoint checkpoints/latest.pth
```

---

## Webcam inference

```bash
python webcam.py --checkpoint checkpoints/latest.pth
```

Press `s` to save snapshot, `q` to quit.

---

## ONNX export (for browser demo)

```bash
pip install onnx onnxruntime onnx-simplifier
python export_onnx.py --checkpoint checkpoints/latest.pth
```

Outputs `docs/model.onnx` (~57 MB, fp32). Int8 skipped: ConvInteger ops unsupported by onnxruntime-web WASM.

---

## Stack

PyTorch · torchvision · OpenCV · ONNX Runtime · NumPy · h5py · CUDA fp16
