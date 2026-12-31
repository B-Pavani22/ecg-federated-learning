"""
backbone.py
===========
Shared backbone: 1D-CNN + small Transformer encoder.

Architecture:
  Input: (batch, 12, 5000)  – 12 leads × 5000 samples
  → CNN block × 3: depthwise-separable 1D conv, BN, GELU, MaxPool
  → Reshape to (batch, seq_len, d_model) for Transformer
  → 2-layer Transformer encoder (multi-head self-attention + FFN)
  → Global average pooling → feature vector of size d_model

The backbone is shared across clients and aggregated by the FL server.

Design choices:
- Depthwise-separable convolution reduces parameter count → smaller comm. cost.
- LayerNorm (not BatchNorm) inside Transformer to avoid issues with small batches.
- Output: (batch, d_model) embedding for the adapter.
"""

import torch
import torch.nn as nn
import math


class DepthwiseSeparableConv1d(nn.Module):
    """
    Depthwise + pointwise 1D convolution.
    Reduces parameters by ~kernel_size× vs standard conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels, in_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding, groups=in_channels, bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class CNNBlock(nn.Module):
    """
    One CNN stage: DepthwiseSepConv → BN → GELU → MaxPool.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 7,
        pool_size: int = 4,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = DepthwiseSeparableConv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.pool = nn.MaxPool1d(pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.bn(self.conv(x))))


class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding.
    Adds position information before the Transformer.
    """

    def __init__(self, d_model: int, max_len: int = 1000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CNNTransformerBackbone(nn.Module):
    """
    Shared backbone: 1D-CNN + Transformer encoder.

    Parameters
    ----------
    num_leads : int
        Number of ECG leads (12)
    cnn_channels : list[int]
        Out-channels for each CNN stage (e.g. [32, 64, 128])
    cnn_kernel_size : int
        Kernel size for depthwise conv
    d_model : int
        Transformer hidden size (must equal last CNN channel)
    nhead : int
        Number of attention heads
    num_transformer_layers : int
        Number of Transformer encoder layers
    dim_feedforward : int
        FFN hidden size in Transformer
    dropout : float
    """

    def __init__(
        self,
        num_leads: int = 12,
        cnn_channels: list = None,
        cnn_kernel_size: int = 7,
        d_model: int = 128,
        nhead: int = 4,
        num_transformer_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [32, 64, 128]

        # CNN stages (3 blocks, each with MaxPool(4) → seq_len shrinks by 64×)
        cnn_stages = []
        in_ch = num_leads
        for out_ch in cnn_channels:
            cnn_stages.append(CNNBlock(in_ch, out_ch, kernel_size=cnn_kernel_size))
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_stages)

        # Project CNN output channels to d_model if needed
        self.proj = (
            nn.Linear(cnn_channels[-1], d_model)
            if cnn_channels[-1] != d_model
            else nn.Identity()
        )

        self.pos_enc = PositionalEncoding(d_model, max_len=1000, dropout=dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,     # Pre-LN: more stable training
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers
        )

        self.d_model = d_model
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, num_leads, seq_len)

        Returns
        -------
        features : (batch, d_model)
        """
        # CNN: (B, leads, 5000) → (B, channels, seq_len')
        cnn_out = self.cnn(x)                     # (B, 128, ~78)

        # Rearrange for Transformer: (B, seq_len', d_model)
        z = cnn_out.permute(0, 2, 1)              # (B, seq', 128)
        z = self.proj(z)                           # (B, seq', d_model)
        z = self.pos_enc(z)

        # Transformer
        z = self.transformer(z)                   # (B, seq', d_model)

        # Global average pooling → (B, d_model)
        features = z.mean(dim=1)
        return features

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
