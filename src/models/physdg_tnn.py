"""
Core Innovation Model: PhysDG-TNN
(Physics-Guided & Domain-Generalized Thermal Neural Network)

Two tightly coupled innovations addressing the exact failure modes of vanilla Thermal-NN
observed in Step 2 on Track B (Extreme Cross-Regime OOD Split):
1. Physics-Decomposed Loss + Temperature-Coupled Copper Feedback + Convective Conductance
   + Unconditionally Stable Semi-Implicit Stiff Integration:
   - Replaces saturating pure-MLP power loss with non-negative electromechanical basis terms:
       P_phys = k_Cu * I_s^2 * (1 + alpha_Cu * (T_winding - T_ref))
              + k_fe1 * |w| * U_s + k_fe2 * w^2 + k_fe3 * |w| * I_s^2
              + k_pm_load * |T_pm - T_ref| * I_s^2 (optional via residual)
     plus a bounded tanh neural residual Delta_p for local nonlinearities.
   - Replaces bounded sigmoid conductance with softplus linear-in-|w| convective prior + residual.
   - Replaces explicit Euler with exact closed-form Semi-Implicit update (zero matrix inversion!):
       x_{i, t+1} = x_{i, t} + [ (dt/C_i) * (p_i + flux_i) ] / [ 1 + (dt/C_i) * sum_j G_{ij} ]
2. Cross-Regime Domain Generalization (V-REx + lightweight CORAL):
   - Equalizes per-domain risk across physical source domains {D1, D2, D3}
   - Penalizes risk variance Var_d(L_d) (V-REx) and bottleneck covariance shift (CORAL).

Also supports clean ablation flag `use_phys_semi=False` to share the exact training loop in Step 4.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysDGTNN(nn.Module):
    """
    Feature index convention from src/data_utils.py INPUT_FEAT_COLS:
      0:u_d, 1:u_q, 2:i_d, 3:i_q, 4:motor_speed, 5:torque,
      6:i_s, 7:i_s_sq, 8:u_s, 9:p_elec, 10:p_mech, 11:abs_speed
    Internal target node index convention:
      0:pm, 1:stator_yoke, 2:stator_tooth, 3:stator_winding
    """

    def __init__(
        self,
        n_u: int = 12,
        n_e: int = 2,
        n_x: int = 4,
        hidden_size: int = 32,
        dt: float = 0.5,
        init_log_inv_cap: float = -6.0,
        use_phys_semi: bool = True,
    ):
        super().__init__()
        self.n_u = n_u
        self.n_e = n_e
        self.n_ue = n_u + n_e  # 14
        self.n_x = n_x
        self.n_total = n_x + n_e  # 6
        self.dt = float(dt)
        self.use_phys_semi = bool(use_phys_semi)

        # 14 active undirected edges: 6 internal-internal + 8 internal-boundary
        rows, cols, inc_rows = [], [], []
        for i in range(n_x):
            for j in range(i + 1, self.n_total):
                rows.append(i)
                cols.append(j)
                r = [0.0] * n_x
                r[i] = 1.0
                if j < n_x:
                    r[j] = -1.0
                inc_rows.append(r)
        self.register_buffer("edge_i", torch.tensor(rows, dtype=torch.long))
        self.register_buffer("edge_j", torch.tensor(cols, dtype=torch.long))
        inc_t = torch.tensor(inc_rows, dtype=torch.float32)  # (14, 4)
        self.register_buffer("inc_matrix", inc_t)
        self.register_buffer("abs_inc_matrix", torch.abs(inc_t))  # (14, 4) for semi-implicit diagonal
        self.n_edges = len(rows)

        in_dim = self.n_ue + n_x  # 18
        # Conductance sub-network
        self.g_fc1 = nn.Linear(in_dim, hidden_size)
        self.g_fc2 = nn.Linear(hidden_size, self.n_edges)
        self.log_g_scale = nn.Parameter(torch.zeros(self.n_edges))

        # Power loss sub-network
        self.p_fc1 = nn.Linear(in_dim, hidden_size)
        self.p_fc2 = nn.Linear(hidden_size, n_x)
        nn.init.constant_(self.p_fc2.bias, -2.5 if not use_phys_semi else 0.0)
        self.log_p_scale = nn.Parameter(torch.zeros(n_x))

        # --- Innovation 1: Physics-decomposed loss & convective conductance priors ---
        # Loss basis (4 terms -> 4 nodes): [I_s^2*(1+alpha*dT_w), |w|*U_s, w^2, |w|*I_s^2]
        self.raw_k_phys = nn.Parameter(torch.full((4, n_x), -1.5))
        # Copper positive temperature coefficient in normalized units (alpha_Cu * 200 ~ 0.786)
        self.raw_alpha_cu = nn.Parameter(torch.tensor(0.0))  # sigmoid*1.5 -> ~0.75 initially
        # Convective conductance prior: G_prior = softplus(g0 + g_w * |w|)
        self.g_bias = nn.Parameter(torch.full((self.n_edges,), -0.5))
        self.raw_g_spd = nn.Parameter(torch.full((self.n_edges,), -2.0))
        # Bounded residual scaling for MLP corrections
        self.raw_res_p_scale = nn.Parameter(torch.full((n_x,), -2.5))
        self.raw_res_g_scale = nn.Parameter(torch.full((self.n_edges,), -1.0))

        # Learnable positive inverse thermal capacities C_i^{-1} = exp(log_inv_cap_i)
        # Mild multi-scale prior: winding (idx 3) slightly faster than rotor pm (idx 0)
        cap_init = torch.tensor(
            [init_log_inv_cap - 0.3, init_log_inv_cap - 0.1, init_log_inv_cap + 0.1, init_log_inv_cap + 0.4],
            dtype=torch.float32,
        )
        self.log_inv_cap = nn.Parameter(cap_init)

    @torch.jit.export
    def init_state(self, x0: torch.Tensor) -> torch.Tensor:
        return x0

    def forward(
        self,
        u_seq: torch.Tensor,
        e_seq: torch.Tensor,
        x0: torch.Tensor,
        dt_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            preds: (T, B, 4) normalized temperatures
            x_last: (B, 4) final internal state
            h_feat: (B, H) mean bottleneck representation across chunk (for CORAL DG alignment)
        """
        ue_seq = torch.cat([u_seq, e_seq], dim=-1)  # (T, B, 14)
        g_w1_ue = self.g_fc1.weight[:, : self.n_ue].t().contiguous()
        g_w1_x = self.g_fc1.weight[:, self.n_ue :].t().contiguous()
        p_w1_ue = self.p_fc1.weight[:, : self.n_ue].t().contiguous()
        p_w1_x = self.p_fc1.weight[:, self.n_ue :].t().contiguous()

        g_ue = torch.matmul(ue_seq, g_w1_ue) + self.g_fc1.bias  # (T, B, H)
        p_ue = torch.matmul(ue_seq, p_w1_ue) + self.p_fc1.bias  # (T, B, H)

        g_scale = torch.exp(self.log_g_scale.clamp(-4.0, 2.0)).unsqueeze(0)
        p_scale = torch.exp(self.log_p_scale.clamp(-4.0, 2.0)).unsqueeze(0)
        dt_inv_cap = (self.dt * dt_scale) * torch.exp(self.log_inv_cap.clamp(-12.0, -1.0)).unsqueeze(0)

        # Precompute non-saturating electromechanical basis across the entire chunk (T, B, ...)
        i_s_sq_n = u_seq[:, :, 7:8].clamp(min=0.0)        # I_s^2 / max_train
        u_s_n = u_seq[:, :, 8:9].clamp(min=0.0)           # U_s / max_train
        abs_spd_n = u_seq[:, :, 11:12].clamp(min=0.0)     # |w| / max_train
        spd_us = abs_spd_n * u_s_n
        spd_sq = abs_spd_n * abs_spd_n
        spd_is2 = abs_spd_n * i_s_sq_n
        # Basis indices 1..3 (non-copper) pre-multiplied outside loop!
        k_phys = F.softplus(self.raw_k_phys)              # (4, 4)
        k_cu = k_phys[0:1, :]                             # (1, 4)
        p_noncu_seq = (
            spd_us * k_phys[1:2, :]
            + spd_sq * k_phys[2:3, :]
            + spd_is2 * k_phys[3:4, :]
        )  # (T, B, 4)
        alpha_cu = 1.5 * torch.sigmoid(self.raw_alpha_cu)  # [0, 1.5], physical Cu ~ 0.786
        g_spd = F.softplus(self.raw_g_spd).unsqueeze(0)    # (1, 14)
        g_prior_seq = self.g_bias.view(1, 1, -1) + abs_spd_n * g_spd.unsqueeze(0)  # (T, B, 14)
        res_p_scale = F.softplus(self.raw_res_p_scale).unsqueeze(0)  # (1, 4)
        res_g_scale = F.softplus(self.raw_res_g_scale).unsqueeze(0)  # (1, 14)

        t_len = u_seq.shape[0]
        b_size = u_seq.shape[1]
        preds = torch.empty((t_len, b_size, self.n_x), device=u_seq.device, dtype=u_seq.dtype)
        h_accum = torch.zeros((b_size, self.g_fc1.out_features), device=u_seq.device, dtype=u_seq.dtype)
        x = x0

        if self.use_phys_semi:
            for t in range(t_len):
                g_h = torch.tanh(g_ue[t] + torch.matmul(x, g_w1_x))
                h_accum = h_accum + g_h
                g_res = res_g_scale * torch.tanh(F.linear(g_h, self.g_fc2.weight, self.g_fc2.bias))
                # Softplus positive convective conductance (stable under semi-implicit!)
                g_vals = F.softplus(g_prior_seq[t] + g_res) * g_scale

                p_h = torch.tanh(p_ue[t] + torch.matmul(x, p_w1_x))
                # Temperature-coupled copper loss: I_s^2 * (1 + alpha_cu * (T_winding - 25C)/200C)
                t_w_corr = (1.0 + alpha_cu * (x[:, 3:4] - 0.125)).clamp(min=0.5, max=2.5)
                p_cu = (i_s_sq_n[t] * t_w_corr) * k_cu
                p_res = res_p_scale * F.softplus(F.linear(p_h, self.p_fc2.weight, self.p_fc2.bias) - 2.0)
                # Strictly non-negative total loss with exact zero-load floor & non-saturating extrapolation
                p_vals = (p_cu + p_noncu_seq[t] + p_res) * p_scale

                temps = torch.cat([x, e_seq[t]], dim=-1)
                dT = temps.index_select(1, self.edge_j) - temps.index_select(1, self.edge_i)
                flux = torch.matmul(g_vals * dT, self.inc_matrix)
                diag_g = torch.matmul(g_vals, self.abs_inc_matrix)

                # Unconditionally stable closed-form Semi-Implicit update
                num = dt_inv_cap * (p_vals + flux)
                den = 1.0 + dt_inv_cap * diag_g
                x = x + num / den
                preds[t] = x
        else:
            # Exact base Thermal-NN mode (for Step 4 controlled ablation!)
            for t in range(t_len):
                g_h = torch.tanh(g_ue[t] + torch.matmul(x, g_w1_x))
                h_accum = h_accum + g_h
                g_vals = torch.sigmoid(F.linear(g_h, self.g_fc2.weight, self.g_fc2.bias)) * g_scale
                p_h = torch.tanh(p_ue[t] + torch.matmul(x, p_w1_x))
                p_vals = F.softplus(F.linear(p_h, self.p_fc2.weight, self.p_fc2.bias)) * p_scale
                temps = torch.cat([x, e_seq[t]], dim=-1)
                dT = temps.index_select(1, self.edge_j) - temps.index_select(1, self.edge_i)
                flux = torch.matmul(g_vals * dT, self.inc_matrix)
                x = x + (dt_inv_cap * (p_vals + flux)).clamp(-0.25, 0.25)
                preds[t] = x

        h_feat = h_accum / float(t_len)
        return preds, x, h_feat
