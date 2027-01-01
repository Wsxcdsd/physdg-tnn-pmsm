"""
Baseline 1: Pure Black-Box GRU temporal model for PMSM thermal estimation.
Initialized fairly from t=0 ground-truth temperature x0 via a linear hidden-state projection.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class BlackBoxGRU(nn.Module):
    def __init__(
        self,
        n_u: int = 12,
        n_e: int = 2,
        n_x: int = 4,
        hidden_size: int = 28,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_x = n_x

        self.init_h = nn.Linear(n_x, num_layers * hidden_size)
        self.gru = nn.GRU(
            input_size=n_u + n_e,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )
        self.head = nn.Linear(hidden_size, n_x)

    def init_state(self, x0: torch.Tensor) -> torch.Tensor:
        # x0: (B, n_x) -> h0: (num_layers, B, hidden_size)
        b = x0.shape[0]
        h = torch.tanh(self.init_h(x0))
        return h.view(b, self.num_layers, self.hidden_size).permute(1, 0, 2).contiguous()

    def forward(
        self,
        u_seq: torch.Tensor,
        e_seq: torch.Tensor,
        h0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            u_seq: (T, B, n_u)
            e_seq: (T, B, n_e)
            h0: (num_layers, B, hidden_size)
        Returns:
            y_pred: (T, B, n_x) predicted normalized temperatures
            h_last: (num_layers, B, hidden_size)
        """
        inp = torch.cat([u_seq, e_seq], dim=-1)
        out, h_last = self.gru(inp, h0)
        y_pred = self.head(out)
        return y_pred, h_last
