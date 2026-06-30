# RSNA Pneumonia Detection — Fast R-CNN vs Faster R-CNN

Object detection on chest X-rays using the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) dataset.

## Models

| Model | Backbone | Optimizer | Best mAP |
|-------|----------|-----------|----------|
| Fast R-CNN | VGG16 | SGD + Nesterov | 0.7585 |
| Faster R-CNN | ResNet50-FPN | AdamW | 0.6993 |

## Setup

```bash
pip install pydicom opencv-python-headless albumentations torch torchvision
```

## Dataset

Download via Kaggle API:

```bash
kaggle competitions download -c rsna-pneumonia-detection-challenge
```

Or add directly on Kaggle: **Add Data → RSNA Pneumonia Detection Challenge**

## Training

All training is in `pneumonia_detection.ipynb`. Key config:

```python
IMG_SIZE   = 512
BATCH_SIZE = 8
NUM_EPOCHS = 10
LR_FAST    = 1e-3   # SGD
LR_FRCNN   = 5e-4   # AdamW
```

## Results

Evaluated using the official RSNA mAP metric averaged over IoU thresholds [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75].

Fast R-CNN converged faster and more stably. Faster R-CNN has stronger architectural potential but requires more careful tuning.

## Structure

```
├── pneumonia_detection.ipynb   # main notebook
├── fast_rcnn_best.pth          # Fast R-CNN weights
├── faster_rcnn_best.pth        # Faster R-CNN weights
└── README.md
```