"""
Baseline: Pure Black-Box 2-layer LSTM temporal model for PMSM thermal estimation.
Parameter-matched to BlackBoxGRU (~9.2k vs 8.96k) and initialized fairly from t=0
ground-truth temperature x0 via linear projections to (h0, c0).
"""

from typing import Tuple

import torch
import torch.nn as nn


class BlackBoxLSTM(nn.Module):
    def __init__(
        self,
        n_u: int = 12,
        n_e: int = 2,
        n_x: int = 4,
        hidden_size: int = 24,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_x = n_x

        self.init_hc = nn.Linear(n_x, 2 * num_layers * hidden_size)
        self.lstm = nn.LSTM(
            input_size=n_u + n_e,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )
        # Positive forget-gate bias (+2.0) prevents cell-state vanishing across long thermal horizons
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                n = param.size(0)
                with torch.no_grad():
                    param.data[n // 4 : n // 2].fill_(2.0)
        self.head = nn.Linear(hidden_size, n_x)

    def init_state(self, x0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x0: (B, n_x) -> (h0, c0), each (num_layers, B, hidden_size)
        b = x0.shape[0]
        hc = torch.tanh(self.init_hc(x0)).view(b, 2, self.num_layers, self.hidden_size)
        h0 = hc[:, 0].permute(1, 0, 2).contiguous()
        c0 = hc[:, 1].permute(1, 0, 2).contiguous()
        return h0, c0

    def forward(
        self,
        u_seq: torch.Tensor,
        e_seq: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        inp = torch.cat([u_seq, e_seq], dim=-1)
        out, state_last = self.lstm(inp, state)
        y_pred = self.head(out)
        return y_pred, state_last
