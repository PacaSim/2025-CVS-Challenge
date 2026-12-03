# Temporal CVS Assessment with SwinV2

Multi-label classification of the **Critical View of Safety (CVS)** in laparoscopic cholecystectomy videos, built for the **SAGES CVS Challenge 2025**.

For each sampled frame of a video, the model predicts the three CVS criteria:

| Label | Criterion |
|-------|-----------|
| C1 | Two structures (cystic duct and cystic artery) are seen entering the gallbladder |
| C2 | The hepatocystic triangle is cleared of fat and fibrous tissue |
| C3 | The lower third of the gallbladder is separated from the liver bed |

## Method

```
video frames [B, T, 3, 512, 512]
        │
        ▼
 SwinV2-B backbone (frozen) ──► class_head ──► frame-level logits  [B, T, 3]
        │ features [B, T, 1024]
        ▼
 temporal module (LSTM / Transformer / TCN) ──► temporal logits [B, T, 3]
```

Training has two stages:

1. **Frame-level:** a SwinV2-B (`SwinV2_SP`: classification head plus an auxiliary regression head) is fine-tuned on individual frames. *The training code for this stage is not part of this repository.*
2. **Temporal:** the stage-1 weights initialise the backbone and `class_head`, the backbone is frozen, and a temporal module is trained on whole frame sequences. Loss = `BCE(frame logits) + BCE(temporal logits)`.

Temporal models available (`--model`):

| Name | Temporal module |
|------|-----------------|
| `SwinV2_LSTM` | 2-layer LSTM (hidden 256) |
| `SwinV2_Transformer` | 6-layer Transformer encoder with sinusoidal positional encoding |
| `SwinV2_TCN` | 3-level Temporal Convolutional Network (causal, dilated) |

## Results

**Temporal models** (stage 2)

| Model | F1 | MSE | mAP | Balanced Acc. |
|-------|:--:|:---:|:---:|:-------------:|
| SwinV2-B + TCN | **0.8931** | **0.0419** | **0.9521** | 0.9240 |
| SwinV2-B + Transformer | 0.8754 | 0.0460 | 0.9425 | 0.9255 |
| SwinV2-B + LSTM | 0.8864 | 0.0457 | 0.9458 | **0.9269** |
| SwinV2-B + BiLSTM† | 0.8538 | 0.0439 | 0.8916 | 0.8888 |

**Frame-level backbones** (stage 1)

| Model | F1 | Accuracy | mAP | Balanced Acc. |
|-------|:--:|:--------:|:---:|:-------------:|
| SwinV2-B | **0.6988** | 0.7885 | **0.7948** | **0.7932** |
| Swin-B | 0.6820 | **0.7968** | 0.7644 | 0.7776 |
| ViT-B/16 | 0.6264 | 0.7437 | 0.6674 | 0.7606 |
| ResNet-50† | 0.4784 | 0.7274 | 0.5971 | 0.4322 |
| EfficientNet-B4† | 0.4277 | 0.6750 | 0.4992 | 0.4603 |

F1, mAP and balanced accuracy are macro-averaged over C1–C3. † Not implemented in this repository.

## Project structure

```
.
├── main.py                    # train a temporal model
├── test.py                    # evaluate a trained model, save metrics + confusion matrices
├── utils.py                   # transforms, metrics, helpers
├── datasets/
│   └── datasets.py            # video-level multi-label dataset
├── models/
│   ├── models.py              # frame-level and temporal models, build_model()
│   └── tcn.py                 # Temporal Convolutional Network
└── scripts/
    └── compute_mean_std.py    # dataset channel mean / std
```

## Setup

```bash
conda create -n cvs python=3.9 -y
conda activate cvs
pip install -r requirements.txt
```

Tested with Python 3.9, PyTorch 2.0.0 and torchvision 0.15.1 (CUDA 11.8).

## Data

The SAGES CVS Challenge 2025 dataset is **not included** in this repository. Get it from the challenge organisers, then arrange it as follows:

```
Sages_Challenge_2025/
├── annotation/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── images/
    └── {video_id}_{frame_idx}.jpg
```

Each CSV contains one row per frame:

```
frame_name,video,c1,c2,c3,c1_soft,c2_soft,c3_soft
d127d86d-..._150,d127d86d-...,0,1,0,0.0,0.5,0.0
```

- `c1`–`c3`: binary (hard) labels used for training and evaluation
- `c*_soft`: averaged rater scores (loaded but not used by the current loss)

Each dataset item is one video: all of its frames, sorted by `frame_idx`. In our split every video has 18 frames.

Images are normalised with dataset statistics (`utils.py`). To recompute them:

```bash
python scripts/compute_mean_std.py --img-dir Sages_Challenge_2025/images
```

## Training

Training starts from a stage-1 frame-level checkpoint (by default `checkpoint/best_SWINv2.pth`). This checkpoint and the trained model weights are not distributed with this repository. If the file is missing, training falls back to the ImageNet-pretrained SwinV2-B backbone and prints a warning.

```bash
python main.py --model SwinV2_TCN \
               --data-root Sages_Challenge_2025 \
               --frame-ckpt checkpoint/best_SWINv2.pth \
               --batch-size 4 --epochs 100 --lr 1e-4
```

Outputs in `--output-dir` (default `checkpoint/`):

- `latest_{model}.pth`: weights after the last epoch
- `best_{model}.pth`: weights with the best validation mAP of the temporal head
- `train_{model}.log`: per-iteration losses and per-epoch metrics

Run `python main.py -h` to see every option.

## Evaluation

```bash
python test.py --model SwinV2_Transformer \
               --checkpoint checkpoint/best_SwinV2_Transformer.pth \
               --split test
```

The script reports macro F1, accuracy, precision, recall, balanced accuracy, AUC and mAP for both the frame-level and temporal heads. It saves `{model}_{split}_metrics.json` and a confusion matrix for each criterion in `results/`.

## Acknowledgements

- SAGES CVS Challenge 2025 organisers, for the dataset and annotations
- Swin Transformer V2 from [torchvision](https://pytorch.org/vision/stable/models/swin_transformer.html)
- The TCN implementation follows [locuslab/TCN](https://github.com/locuslab/TCN)

## License

The code in this repository is released under the [MIT License](LICENSE). The SAGES CVS Challenge 2025 dataset is subject to its own terms of use and is not covered by this license.
