"""
Baseline: Strictly Causal Dilated 1D Temporal Convolutional Network (TCN)
for PMSM thermal soft-sensing (parameter-matched ~8.2k params).

Design guarantees zero future leakage and strict Red Line 3 compliance:
  - Every dilated Conv1d uses left-only causal padding: pad = (kernel_size - 1) * dilation.
  - Uses ONLY t=0 initial state x0 (broadcast as static context + residual offset),
    never feeding any ground-truth temperatures for t > 0.
  - Dilations [1, 4, 16, 64, 256, 512, 1024] with 2 convs/block (k=3) yield a causal
    receptive field of 7,509 timesteps (~62.6 min at 2 Hz), covering slow rotor heat soak.
"""

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.gelu(self.conv1(F.pad(x, (self.pad, 0))))
        h = F.gelu(self.conv2(F.pad(h, (self.pad, 0))))
        return x + h


class BlackBoxTCN(nn.Module):
    def __init__(
        self,
        n_u: int = 12,
        n_e: int = 2,
        n_x: int = 4,
        channels: int = 14,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 4, 16, 64, 256, 512, 1024),
    ):
        super().__init__()
        self.n_x = n_x
        self.stem = nn.Conv1d(n_u + n_e + n_x, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [CausalResBlock(channels, kernel_size, d) for d in dilations]
        )
        self.head = nn.Conv1d(channels, n_x, kernel_size=1)

    def init_state(self, x0: torch.Tensor) -> torch.Tensor:
        return x0

    def forward(
        self,
        u_seq: torch.Tensor,
        e_seq: torch.Tensor,
        x0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            u_seq: (T, B, n_u)
            e_seq: (T, B, n_e)
            x0: (B, n_x) initial temperature at t=0 only
        Returns:
            y_pred: (T, B, n_x)
            y_last: (B, n_x)
        """
        t_len = u_seq.shape[0]
        x0_seq = x0.unsqueeze(0).expand(t_len, -1, -1)  # (T, B, n_x)
        inp = torch.cat([u_seq, e_seq, x0_seq], dim=-1)  # (T, B, F)
        # Transpose to (B, F, T) for Conv1d
        h = inp.permute(1, 2, 0).contiguous()
        h = F.gelu(self.stem(h))
        for blk in self.blocks:
            h = blk(h)
        delta = self.head(h).permute(2, 0, 1).contiguous()  # (T, B, n_x)
        y_pred = x0_seq + delta
        return y_pred, y_pred[-1]
