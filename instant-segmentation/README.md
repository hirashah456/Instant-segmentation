# 🔬 Instant Instance Segmentation

A comparative study of instance segmentation models — **Mask R-CNN (torchvision)** and **Detectron2** — evaluated on the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📋 Overview

This project demonstrates **real-time instance segmentation** using two state-of-the-art architectures:

| Model | Framework | Backbone | Notes |
|---|---|---|---|
| Mask R-CNN | torchvision | ResNet-50 + FPN | Pretrained on COCO |
| Mask R-CNN (R-50-FPN-3x) | Detectron2 | ResNet-50 + FPN | COCO model zoo |

Both pipelines are applied to pet images and produce per-instance segmentation masks with confidence scores.

---

## 🗂️ Repository Structure

```
instant-segmentation/
├── notebooks/
│   └── instant_segmentation.ipynb   # Main experiment notebook
├── scripts/
│   └── run_segmentation.py          # Standalone inference script
├── outputs/                         # Saved visualizations (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/instant-segmentation.git
cd instant-segmentation
```

### 2. Install base dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Detectron2

```bash
# Linux (CUDA 11.8)
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html

# CPU-only / macOS
pip install git+https://github.com/facebookresearch/detectron2.git
```

> **Note:** Detectron2 requires a CUDA-compatible GPU for best performance. CPU inference is supported but slow.

---

## 🚀 Usage

### Run the notebook

```bash
jupyter notebook notebooks/instant_segmentation.ipynb
```

### Run the standalone script

```bash
python scripts/run_segmentation.py --model maskrcnn --images ./data/oxford-iiit-pet/images --num 5
python scripts/run_segmentation.py --model detectron2 --images ./data/oxford-iiit-pet/images --num 5
```

---

## 📦 Dataset

The [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) is automatically downloaded via `torchvision`:

```python
from torchvision.datasets import OxfordIIITPet
dataset = OxfordIIITPet(root='./data', download=True, target_types='segmentation')
```

37 pet categories · 7,349 images · pixel-level trimap segmentation masks.

---

## 📊 Results

Predictions are overlaid on input images with semi-transparent masks (α = 0.5) for all detections with confidence score > 0.5.

| Model | Avg. Inference Time (CPU) | Avg. Inference Time (GPU) |
|---|---|---|
| Mask R-CNN (torchvision) | ~2.1s/image | ~0.08s/image |
| Mask R-CNN (Detectron2) | ~2.4s/image | ~0.07s/image |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

---

## 📄 License

[MIT](LICENSE)
