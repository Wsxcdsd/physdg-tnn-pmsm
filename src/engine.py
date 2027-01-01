"""
Unified training and strict Open-Loop Rollout evaluation engine.
Supports both ERM (Baselines) and future Multi-Source DG losses (V-REx + CORAL for Step 3).
"""

import copy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data_utils import ProfileDataset, compute_metrics_celsius


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_open_loop(
    model: nn.Module,
    dataset: ProfileDataset,
    batch_size: int = 16,
) -> Tuple[Dict, torch.Tensor]:
    """
    Red Line 3: Strict full-sequence Open-Loop Rollout.
    Initializes hidden/thermal state ONCE at t=0 using ground-truth x0,
    then rolls out autonomously across the entire profile length with zero teacher forcing.
    """
    model.eval()
    t_max, n_prof, n_x = dataset.y.shape
    preds_all = torch.zeros_like(dataset.y)

    for start in range(0, n_prof, batch_size):
        end = min(start + batch_size, n_prof)
        max_len = int(dataset.lengths[start:end].max().item())
        u_sub = dataset.u[:max_len, start:end, :]
        e_sub = dataset.e[:max_len, start:end, :]
        raw_u_sub = dataset.raw_u[:max_len, start:end, :]
        x0 = dataset.y[0, start:end, :]
        h0 = model.init_state(x0)

        preds_sub, _ = model(u_sub, e_sub, h0)
        preds_all[:max_len, start:end, :] = preds_sub

    metrics = compute_metrics_celsius(preds_all, dataset.y, dataset.mask, dataset.profile_ids)
    return metrics, preds_all


def train_erm_tbptt(
    model: nn.Module,
    train_ds: ProfileDataset,
    val_ds: ProfileDataset,
    epochs: int = 120,
    tbptt_len: int = 512,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    seed: int = 42,
    eval_every: int = 5,
    log_every: int = 10,
    device: Optional[torch.device] = None,
    ckpt_path: Optional[str] = None,
    pm_loss_weight: float = 1.0,
) -> Dict:
    """
    Train sequence model via full-profile TBPTT without resetting state between chunks
    (matches open-loop rollout semantics during training!).
    """
    set_seed(seed)
    if device is None:
        device = next(model.parameters()).device

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    t_max, n_prof, n_x = train_ds.y.shape
    node_weights = torch.tensor([pm_loss_weight, 1.0, 1.0, 1.0], device=device, dtype=torch.float32)

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = None
    history: List[Dict] = []

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        # Initialize state ONCE at t=0 for all training profiles
        h = model.init_state(train_ds.y[0])
        epoch_loss_sum = 0.0
        n_chunks = 0

        for s in range(0, t_max, tbptt_len):
            e_idx = min(s + tbptt_len, t_max)
            m_chunk = train_ds.mask[s:e_idx]  # (chunk, N)
            if not m_chunk.any():
                continue

            # Only compute forward on profiles still active in this chunk for extra speed!
            active = m_chunk.any(dim=0)
            u_c = train_ds.u[s:e_idx, active, :]
            e_c = train_ds.e[s:e_idx, active, :]
            raw_u_c = train_ds.raw_u[s:e_idx, active, :]
            y_c = train_ds.y[s:e_idx, active, :]
            m_c = m_chunk[:, active]

            if isinstance(h, torch.Tensor):
                # Handles GRU (L, B, H) vs TNN (B, 4)
                if h.dim() == 3:
                    h_act = h[:, active, :]
                else:
                    h_act = h[active, :]
            else:
                raise TypeError("Unsupported state type")

            optimizer.zero_grad(set_to_none=True)
            preds_c, h_next_act = model(u_c, e_c, h_act)

            sq_err = (preds_c - y_c) ** 2 * node_weights.view(1, 1, -1)
            loss = sq_err[m_c].mean()

            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            # Detach hidden state for next TBPTT chunk & write back active entries
            h_detached = h_next_act.detach()
            if h.dim() == 3:
                h_new = h.detach().clone()
                h_new[:, active, :] = h_detached
            else:
                h_new = h.detach().clone()
                h_new[active, :] = h_detached
            h = h_new

            epoch_loss_sum += float(loss.item())
            n_chunks += 1

        scheduler.step()
        train_loss_mse_c = (epoch_loss_sum / max(n_chunks, 1)) * (200.0 ** 2)

        if epoch % eval_every == 0 or epoch == epochs or epoch == 1:
            val_metrics, _ = evaluate_open_loop(model, val_ds)
            val_pm_rmse = val_metrics["pm"]["rmse"]
            val_mean_rmse = val_metrics["node_mean"]["rmse"]
            if val_pm_rmse < best_val_rmse:
                best_val_rmse = val_pm_rmse
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ckpt_path is not None:
                    torch.save(best_state, ckpt_path)
                    import os, shutil
                    drive_root = "/content/drive/MyDrive/PMSM_Thermal_Project/checkpoints"
                    if os.path.exists("/content/drive/MyDrive"):
                        os.makedirs(drive_root, exist_ok=True)
                        shutil.copy2(ckpt_path, os.path.join(drive_root, os.path.basename(ckpt_path)))

            history.append({
                "epoch": epoch,
                "train_mse_c2": train_loss_mse_c,
                "val_pm_rmse": val_pm_rmse,
                "val_pm_maxae": val_metrics["pm"]["max_ae"],
                "val_mean_rmse": val_mean_rmse,
                "elapsed_s": time.time() - t_start,
            })

            if epoch % log_every == 0 or epoch == epochs or epoch == 1:
                print(
                    f"  [Ep {epoch:3d}/{epochs}] "
                    f"train_MSE={train_loss_mse_c:6.2f} | "
                    f"val_pm_RMSE={val_pm_rmse:5.2f}℃ (MaxAE={val_metrics['pm']['max_ae']:5.2f}℃) | "
                    f"val_4node={val_mean_rmse:5.2f}℃ | "
                    f"best={best_val_rmse:5.2f}℃@{best_epoch} | "
                    f"t={time.time() - t_start:5.1f}s"
                )

    total_time = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "best_epoch": best_epoch,
        "best_val_pm_rmse": best_val_rmse,
        "train_time_s": total_time,
        "history": history,
    }
