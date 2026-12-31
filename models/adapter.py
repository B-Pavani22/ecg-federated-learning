"""
adapter.py
==========
Lightweight bottleneck adapter layers for personalization.

Architecture (per adapter):
  input (d_model) → LayerNorm → Linear down (d_model → bottleneck)
  → GELU → Linear up (bottleneck → d_model) → residual add → output

Design:
- Adapters are LOCAL to each hospital; they are NEVER sent to the server.
- This keeps personal patient-distribution information private.
- The bottleneck size controls the trade-off between personalization
  capacity and the fraction of parameters that remain local.
- In the proposed method, only the backbone is aggregated; adapters + heads are frozen
  on the server side and only updated locally.
"""

import torch
import torch.nn as nn


class BottleneckAdapter(nn.Module):
    """
    Bottleneck adapter: Down-project → non-linearity → Up-project + residual.

    Parameters
    ----------
    d_model : int
        Input/output feature dimension (must match backbone output)
    bottleneck_size : int
        Compressed intermediate dimension (e.g. 8, 16, 32, 64)
    dropout : float
        Applied after the up-projection
    """

    def __init__(
        self,
        d_model: int = 128,
        bottleneck_size: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down_proj = nn.Linear(d_model, bottleneck_size, bias=True)
        self.act = nn.GELU()
        self.up_proj = nn.Linear(bottleneck_size, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

        # Initialize: start as near-identity so adapter doesn't disrupt
        # pre-trained backbone at the beginning of local training.
        nn.init.normal_(self.down_proj.weight, std=1e-3)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, d_model)

        Returns
        -------
        (batch, d_model) – same shape as input, adapter output added as residual
        """
        residual = x
        z = self.norm(x)
        z = self.down_proj(z)
        z = self.act(z)
        z = self.up_proj(z)
        z = self.dropout(z)
        return residual + z

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LocalClassifierHead(nn.Module):
    """
    Per-hospital classification head.
    Two-layer MLP: d_model → hidden → num_classes.
    Local only; never aggregated.

    Parameters
    ----------
    d_model : int
    num_classes : int
    hidden_dim : int
        Intermediate dimension (default: d_model // 2)
    dropout : float
    """

    def __init__(
        self,
        d_model: int = 128,
        num_classes: int = 9,
        hidden_dim: int = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or d_model // 2
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, d_model)

        Returns
        -------
        logits : (batch, num_classes)  – raw logits (no sigmoid)
        """
        return self.net(x)
