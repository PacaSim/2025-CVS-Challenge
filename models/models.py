import math
import os
import warnings

import torch
import torch.nn as nn
from torchvision.models import (
    Swin_B_Weights,
    Swin_V2_B_Weights,
    ViT_B_16_Weights,
    swin_b,
    swin_v2_b,
    vit_b_16,
)

from models.tcn import TemporalConvNet


# ---------------------------------------------------------------------------
# Frame-level models (input: [B, 3, H, W])
# ---------------------------------------------------------------------------
class MultiLabelViT(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        self.backbone = vit_b_16(weights=weights)
        in_features = self.backbone.heads.head.in_features
        self.backbone.heads.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class MultiLabelSwin(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = Swin_B_Weights.DEFAULT if pretrained else None
        self.backbone = swin_b(weights=weights)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class MultiLabelSwinV2(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = Swin_V2_B_Weights.DEFAULT if pretrained else None
        self.backbone = swin_v2_b(weights=weights)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class MultiLabelSwinV2_SP(nn.Module):
    """SwinV2-B with a classification head and an auxiliary regression head.

    Its ``backbone.*`` and ``class_head.*`` weights are used to initialise the
    temporal models below.
    """

    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = Swin_V2_B_Weights.DEFAULT if pretrained else None
        self.backbone = swin_v2_b(weights=weights)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Identity()

        self.class_head = nn.Linear(in_features, num_classes)
        self.reg_head = nn.Linear(in_features, 1)

    def forward(self, x):
        feats = self.backbone(x)            # [B, in_features]
        return self.class_head(feats), self.reg_head(feats)


# ---------------------------------------------------------------------------
# Temporal models (input: [B, T, 3, H, W])
#
# All of them use a frozen SwinV2-B backbone as a per-frame feature extractor
# and return two outputs of shape [B, T, num_classes]:
#   1. frame-level logits from the linear ``class_head``
#   2. temporal logits from the sequence module (LSTM / Transformer / TCN)
# ---------------------------------------------------------------------------
class _SwinV2Temporal(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, freeze_backbone=True):
        super().__init__()
        weights = Swin_V2_B_Weights.DEFAULT if pretrained else None
        self.backbone = swin_v2_b(weights=weights)
        self.in_features = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.class_head = nn.Linear(self.in_features, num_classes)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def extract(self, x):
        """Returns frame features [B, T, D] and frame-level logits [B, T, C]."""
        b, t, c, h, w = x.shape
        features = self.backbone(x.view(b * t, c, h, w))
        frame_logits = self.class_head(features).view(b, t, -1)
        return features.view(b, t, -1), frame_logits


class MultiLabelSwinV2_with_LSTM(_SwinV2Temporal):
    def __init__(self, num_classes=3, pretrained=True, hidden_size=256, num_layers=2):
        super().__init__(num_classes, pretrained)
        self.lstm = nn.LSTM(
            input_size=self.in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.lstm_head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        features, frame_logits = self.extract(x)
        lstm_out, _ = self.lstm(features)               # [B, T, hidden]
        return frame_logits, self.lstm_head(lstm_out)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding computed on the fly for any sequence length."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        seq_len, d_model = x.size(1), x.size(2)
        position = torch.arange(seq_len, dtype=torch.float, device=x.device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float, device=x.device) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model, device=x.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return self.dropout(x + pe.unsqueeze(0))


class MultiLabelSwinV2_with_Transformer(_SwinV2Temporal):
    def __init__(self, num_classes=3, pretrained=True, nhead=8, num_encoder_layers=6, dropout=0.1):
        super().__init__(num_classes, pretrained)
        d_model = self.in_features
        self.pos_encoder = PositionalEncoding(d_model=d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.transformer_head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        features, frame_logits = self.extract(x)
        out = self.transformer_encoder(self.pos_encoder(features))
        return frame_logits, self.transformer_head(out)


class MultiLabelSwinV2_with_TCN(_SwinV2Temporal):
    def __init__(self, num_classes=3, pretrained=True, num_channels=(256, 256, 256), kernel_size=3, dropout=0.2):
        super().__init__(num_classes, pretrained)
        self.tcn = TemporalConvNet(
            num_inputs=self.in_features,
            num_channels=list(num_channels),
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.tcn_head = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x):
        features, frame_logits = self.extract(x)
        out = self.tcn(features.transpose(1, 2))        # [B, C, T]
        return frame_logits, self.tcn_head(out.transpose(1, 2))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
FRAME_MODELS = {
    "ViT": MultiLabelViT,
    "Swin": MultiLabelSwin,
    "SwinV2": MultiLabelSwinV2,
    "SwinV2_SP": MultiLabelSwinV2_SP,
}

TEMPORAL_MODELS = {
    "SwinV2_LSTM": MultiLabelSwinV2_with_LSTM,
    "SwinV2_Transformer": MultiLabelSwinV2_with_Transformer,
    "SwinV2_TCN": MultiLabelSwinV2_with_TCN,
}


def build_model(model_name, num_classes, device, frame_ckpt=None, checkpoint=None):
    """Builds a model by name.

    Args:
        model_name: key of ``FRAME_MODELS`` or ``TEMPORAL_MODELS``.
        num_classes: number of output labels.
        device: target device.
        frame_ckpt: (temporal models only) state dict of a trained
            ``SwinV2_SP`` model used to initialise the backbone and
            ``class_head``. Ignored when ``checkpoint`` is given.
        checkpoint: full state dict of this model (e.g. for evaluation).
    """
    if model_name in FRAME_MODELS:
        model = FRAME_MODELS[model_name](num_classes=num_classes)
    elif model_name in TEMPORAL_MODELS:
        model = TEMPORAL_MODELS[model_name](num_classes=num_classes)
        if checkpoint is None and frame_ckpt:
            if os.path.isfile(frame_ckpt):
                state = torch.load(frame_ckpt, map_location="cpu")
                missing, unexpected = model.load_state_dict(state, strict=False)
                print(f"Loaded frame-level weights from {frame_ckpt} "
                      f"({len(missing)} missing / {len(unexpected)} unexpected keys)")
            else:
                warnings.warn(f"Frame-level checkpoint not found: {frame_ckpt}. "
                              "Using ImageNet-pretrained SwinV2 backbone instead.")
    else:
        raise ValueError(
            f"Unknown model name: {model_name}. "
            f"Choose from {list(FRAME_MODELS) + list(TEMPORAL_MODELS)}"
        )

    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))

    return model.to(device)
