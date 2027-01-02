"""
Step B Strong Deep Sequence Baselines Runner (BlackBox-LSTM & Causal BlackBox-TCN).

Supports parallel execution (--model lstm and --model tcn concurrently on GPU)
followed by --model summarize to merge with Step A results and compute paired
statistical significance tests (n=5 seed-level & n=40 profile x seed-level).

Evaluates every baseline strictly under the 3 physical red lines at native 2 Hz:
  - Track B Extreme OOD: 5 seeds [42, 2025, 2026, 7, 1024]
  - Track A Standard: seed 42
  - Leave-One-Domain-Out (D1 / D2 / D3): seed 42
  - 5-Seed Sensor Drift & Current Noise Robustness (batched 13 scenarios)
"""

import argparse
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch
from scipy import stats

import src.data_utils as du
import src.models.blackbox_lstm as lstm_mod
import src.models.blackbox_tcn as tcn_mod
from scripts.run_step_a import load_lodo_fold, metric_row, perturb_dataset, set_seed

DRIVE_ROOT = "/content/drive/MyDrive/PMSM_Thermal_Project"
STEP_A_DIR = os.path.join(DRIVE_ROOT, "step_a")
STEP_B_DIR = os.path.join(DRIVE_ROOT, "step_b")
CKPT_DIR_B = os.path.join(STEP_B_DIR, "checkpoints")


def ensure_dirs() -> None:
    for d in [STEP_B_DIR, CKPT_DIR_B]:
        os.makedirs(d, exist_ok=True)


def log(msg: str, log_path: Optional[str] = None) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


@torch.no_grad()
def eval_seq_model(model: torch.nn.Module, ds: du.ProfileDataset, batch_size: int = 8) -> Tuple[Dict, torch.Tensor]:
    model.eval()
    preds_all = torch.zeros_like(ds.y)
    n_prof = ds.y.shape[1]
    for s in range(0, n_prof, batch_size):
        e = min(s + batch_size, n_prof)
        L = int(ds.lengths[s:e].max().item())
        h0 = model.init_state(ds.y[0, s:e])
        p, _ = model(ds.u[:L, s:e], ds.e[:L, s:e], h0)
        preds_all[:L, s:e] = p
    return du.compute_metrics_celsius(preds_all, ds.y, ds.mask, ds.profile_ids), preds_all


def train_lstm_run(
    tr_full: du.ProfileDataset,
    va_full: du.ProfileDataset,
    te_full: du.ProfileDataset,
    ckpt_out: str,
    seed: int = 42,
    epochs: int = 120,
    tbptt_len: int = 512,
    log_path: Optional[str] = None,
    tag: str = "",
) -> Tuple[int, Dict, float, int]:
    set_seed(seed)
    device = tr_full.u.device
    m = lstm_mod.BlackBoxLSTM(12, 2, 4, hidden_size=24, num_layers=2).to(device)
    params = sum(p.numel() for p in m.parameters() if p.requires_grad)

    if os.path.exists(ckpt_out):
        m.load_state_dict(torch.load(ckpt_out, map_location=device, weights_only=True))
        tm, _ = eval_seq_model(m, te_full)
        log(f"CACHED {tag} BlackBoxLSTM s{seed} | pm RMSE={tm['pm']['rmse']:.3f} MaxAE={tm['pm']['max_ae']:.3f} 4n_RMSE={tm['node_mean']['rmse']:.3f}", log_path)
        return params, tm, 0.0, epochs

    opt = torch.optim.Adam(m.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    best_r, best_ep, best_sd = float("inf"), 0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        m.train()
        h, c = m.init_state(tr_full.y[0])
        for s in range(0, tr_full.y.shape[0], tbptt_len):
            e_idx = min(s + tbptt_len, tr_full.y.shape[0])
            mc = tr_full.mask[s:e_idx]
            if not mc.any():
                continue
            act = mc.any(dim=0)
            opt.zero_grad(set_to_none=True)
            pc, (hn, cn) = m(tr_full.u[s:e_idx, act], tr_full.e[s:e_idx, act], (h[:, act, :], c[:, act, :]))
            loss = ((pc - tr_full.y[s:e_idx, act]) ** 2)[mc[:, act]].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            h2, c2 = h.detach().clone(), c.detach().clone()
            h2[:, act, :] = hn.detach()
            c2[:, act, :] = cn.detach()
            h, c = h2, c2
        sched.step()
        if ep % 10 == 0 or ep == epochs:
            vm, _ = eval_seq_model(m, va_full)
            if vm["pm"]["rmse"] < best_r:
                best_r, best_ep = vm["pm"]["rmse"], ep
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    m.load_state_dict(best_sd)
    torch.save(best_sd, ckpt_out)
    tm, _ = eval_seq_model(m, te_full)
    dur = time.time() - t0
    log(
        f"DONE {tag} BlackBoxLSTM s{seed} ({dur:.1f}s) | "
        f"pm RMSE={tm['pm']['rmse']:.3f} MaxAE={tm['pm']['max_ae']:.3f} "
        f"4n_RMSE={tm['node_mean']['rmse']:.3f} 4n_MaxAE={tm['node_mean']['max_ae']:.3f} "
        f"w_MaxAE={tm['per_node']['stator_winding']['max_ae']:.3f}",
        log_path,
    )
    return params, tm, dur, best_ep


def train_tcn_run(
    tr_full: du.ProfileDataset,
    va_full: du.ProfileDataset,
    te_full: du.ProfileDataset,
    ckpt_out: str,
    seed: int = 42,
    epochs: int = 160,
    batch_size: int = 4,
    log_path: Optional[str] = None,
    tag: str = "",
) -> Tuple[int, Dict, float, int]:
    set_seed(seed)
    device = tr_full.u.device
    m = tcn_mod.BlackBoxTCN(12, 2, 4, channels=14, kernel_size=3, dilations=(1, 4, 16, 64, 256, 512, 1024)).to(device)
    params = sum(p.numel() for p in m.parameters() if p.requires_grad)

    if os.path.exists(ckpt_out):
        m.load_state_dict(torch.load(ckpt_out, map_location=device, weights_only=True))
        tm, _ = eval_seq_model(m, te_full, batch_size=4)
        log(f"CACHED {tag} BlackBoxTCN s{seed} | pm RMSE={tm['pm']['rmse']:.3f} MaxAE={tm['pm']['max_ae']:.3f} 4n_RMSE={tm['node_mean']['rmse']:.3f}", log_path)
        return params, tm, 0.0, epochs

    opt = torch.optim.Adam(m.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    best_r, best_ep, best_sd = float("inf"), 0, None
    n_prof = tr_full.y.shape[1]
    t0 = time.time()

    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(n_prof, device=device)
        for s in range(0, n_prof, batch_size):
            idx = perm[s:s + batch_size]
            L = int(tr_full.lengths[idx].max().item())
            u_b = tr_full.u[:L, idx]
            e_b = tr_full.e[:L, idx]
            y_b = tr_full.y[:L, idx]
            m_b = tr_full.mask[:L, idx]
            opt.zero_grad(set_to_none=True)
            p_b, _ = m(u_b, e_b, y_b[0])
            loss = ((p_b - y_b) ** 2)[m_b].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 10 == 0 or ep == epochs:
            vm, _ = eval_seq_model(m, va_full, batch_size=4)
            if vm["pm"]["rmse"] < best_r:
                best_r, best_ep = vm["pm"]["rmse"], ep
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    m.load_state_dict(best_sd)
    torch.save(best_sd, ckpt_out)
    tm, _ = eval_seq_model(m, te_full, batch_size=4)
    dur = time.time() - t0
    log(
        f"DONE {tag} BlackBoxTCN s{seed} ({dur:.1f}s) | "
        f"pm RMSE={tm['pm']['rmse']:.3f} MaxAE={tm['pm']['max_ae']:.3f} "
        f"4n_RMSE={tm['node_mean']['rmse']:.3f} 4n_MaxAE={tm['node_mean']['max_ae']:.3f} "
        f"w_MaxAE={tm['per_node']['stator_winding']['max_ae']:.3f}",
        log_path,
    )
    return params, tm, dur, best_ep


def run_model_suite(model_kind: str, csv_path: str, splits_path: str, device: torch.device) -> None:
    cfg_name = "BlackBoxLSTM" if model_kind == "lstm" else "BlackBoxTCN"
    log_path = os.path.join(STEP_B_DIR, f"step_b_{model_kind}.log")
    log(f"=== Step B Suite: {cfg_name} on {device} ===", log_path)

    tb_tr, tb_va, tb_te, tb_meta = du.load_track_datasets(csv_path, splits_path, "track_b_ood_extreme", device=device)
    ta_tr, ta_va, ta_te, _ = du.load_track_datasets(csv_path, splits_path, "track_a_standard", device=device)
    feat_scales = np.array(tb_meta["feat_scales"], dtype=np.float32)

    train_fn = train_lstm_run if model_kind == "lstm" else train_tcn_run
    all_seeds = [42, 2025, 2026, 7, 1024]

    trackb_rows, trackb_pp, tracka_rows, lodo_rows = [], [], [], []

    # 1. Track B 5-seed
    for seed in all_seeds:
        ck = os.path.join(CKPT_DIR_B, f"TrackB_{cfg_name}_s{seed}.pt")
        p, tm, dur, ep = train_fn(tb_tr, tb_va, tb_te, ck, seed=seed, log_path=log_path, tag="TrackB")
        trackb_rows.append(metric_row({"track": "TrackB", "config": cfg_name, "seed": seed}, tm, p, dur, ep))
        for pid, pm_d in tm["per_profile_pm"].items():
            trackb_pp.append({
                "config": cfg_name, "seed": seed, "profile_id": int(pid),
                "pm_rmse": round(pm_d["rmse"], 4), "pm_mae": round(pm_d["mae"], 4), "pm_maxae": round(pm_d["max_ae"], 4),
            })
    pd.DataFrame(trackb_rows).to_csv(os.path.join(STEP_B_DIR, f"trackb_5seed_{model_kind}.csv"), index=False)
    pd.DataFrame(trackb_pp).to_csv(os.path.join(STEP_B_DIR, f"trackb_5seed_pp_{model_kind}.csv"), index=False)

    # 2. Track A seed=42
    ck_a = os.path.join(CKPT_DIR_B, f"TrackA_{cfg_name}_s42.pt")
    p, tm, dur, ep = train_fn(ta_tr, ta_va, ta_te, ck_a, seed=42, log_path=log_path, tag="TrackA")
    tracka_rows.append(metric_row({"track": "TrackA", "config": cfg_name, "seed": 42}, tm, p, dur, ep))
    pd.DataFrame(tracka_rows).to_csv(os.path.join(STEP_B_DIR, f"tracka_{model_kind}.csv"), index=False)

    # 3. LODO D1/D2/D3 seed=42
    with open(splits_path, "r", encoding="utf-8") as f:
        source_domains = json.load(f)["track_b_ood_extreme"]["source_domains"]
    df_raw = du.add_physics_features(pd.read_csv(csv_path))
    groups = {int(pid): g.reset_index(drop=True) for pid, g in df_raw.groupby("profile_id", sort=True)}
    for dom in ["D1", "D2", "D3"]:
        tr_d, va_d, te_d, _ = load_lodo_fold(groups, source_domains, dom, device)
        ck_l = os.path.join(CKPT_DIR_B, f"LODO_{dom}_{cfg_name}_s42.pt")
        p, tm, dur, ep = train_fn(tr_d, va_d, te_d, ck_l, seed=42, log_path=log_path, tag=f"LODO_{dom}")
        lodo_rows.append(metric_row({"target_domain": dom, "config": cfg_name, "seed": 42}, tm, p, dur, ep))
    pd.DataFrame(lodo_rows).to_csv(os.path.join(STEP_B_DIR, f"lodo_{model_kind}.csv"), index=False)

    # 4. 5-Seed Sensor Drift & Noise Robustness
    scenarios = [
        ("clean", 0.0, 0.0, 0.0),
        ("coolant_-10C", -10.0, 0.0, 0.0), ("coolant_-5C", -5.0, 0.0, 0.0), ("coolant_-2C", -2.0, 0.0, 0.0),
        ("coolant_+2C", 2.0, 0.0, 0.0), ("coolant_+5C", 5.0, 0.0, 0.0), ("coolant_+10C", 10.0, 0.0, 0.0),
        ("current_1pct", 0.0, 0.0, 1.0), ("current_5pct", 0.0, 0.0, 5.0), ("current_10pct", 0.0, 0.0, 10.0),
        ("ambient_-10C", 0.0, -10.0, 0.0), ("ambient_+10C", 0.0, 10.0, 0.0),
        ("combined_cool+5_curr5pct", 5.0, 0.0, 5.0),
    ]
    perturbed_sets = [perturb_dataset(tb_te, feat_scales, cb, ab, cn, noise_seed=2027) for (_, cb, ab, cn) in scenarios]
    rob_rows = []
    for seed in all_seeds:
        ck = os.path.join(CKPT_DIR_B, f"TrackB_{cfg_name}_s{seed}.pt")
        m = (
            lstm_mod.BlackBoxLSTM(12, 2, 4, hidden_size=24, num_layers=2).to(device)
            if model_kind == "lstm"
            else tcn_mod.BlackBoxTCN(12, 2, 4, channels=14, kernel_size=3, dilations=(1, 4, 16, 64, 256, 512, 1024)).to(device)
        )
        m.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
        m.eval()
        for (sc_name, cb, ab, cn), ds_sc in zip(scenarios, perturbed_sets):
            tm, _ = eval_seq_model(m, ds_sc, batch_size=4)
            rob_rows.append({
                "config": cfg_name, "seed": seed, "scenario": sc_name,
                "coolant_bias_c": cb, "ambient_bias_c": ab, "current_noise_pct": cn,
                "pm_rmse": round(tm["pm"]["rmse"], 4), "pm_maxae": round(tm["pm"]["max_ae"], 4),
                "mean4_rmse": round(tm["node_mean"]["rmse"], 4), "mean4_maxae": round(tm["node_mean"]["max_ae"], 4),
                "winding_maxae": round(tm["per_node"]["stator_winding"]["max_ae"], 4),
            })
    pd.DataFrame(rob_rows).to_csv(os.path.join(STEP_B_DIR, f"robust_{model_kind}.csv"), index=False)
    log(f"=== FINISHED Step B Suite: {cfg_name} ===", log_path)


def run_summarize() -> None:
    # Merge Step A + Step B (LSTM & TCN) for unified 5-seed benchmark, LODO, robustness, & significance tests
    dfs_runs = [pd.read_csv(os.path.join(STEP_A_DIR, "trackb_5seed_all_runs.csv"))]
    dfs_pp = [pd.read_csv(os.path.join(STEP_A_DIR, "trackb_5seed_per_profile.csv"))]
    for mk in ["lstm", "tcn"]:
        dfs_runs.append(pd.read_csv(os.path.join(STEP_B_DIR, f"trackb_5seed_{mk}.csv")))
        dfs_pp.append(pd.read_csv(os.path.join(STEP_B_DIR, f"trackb_5seed_pp_{mk}.csv")))
    rdf = pd.concat(dfs_runs, ignore_index=True)
    ppdf = pd.concat(dfs_pp, ignore_index=True)

    sum_rows = []
    for cfg in ["BlackBoxGRU", "BlackBoxLSTM", "BlackBoxTCN", "Base_ThermalNN", "PhysSemi_Only", "DG_Only", "Full_PhysDG_TNN", "PhysDG_StdREx_0p02"]:
        sub = rdf[rdf["config"] == cfg]
        if len(sub) == 0:
            continue
        sum_rows.append({
            "config": cfg, "n_seeds": len(sub), "params_active": int(sub["params"].iloc[0]),
            "pm_rmse_mean": round(sub["pm_rmse"].mean(), 3), "pm_rmse_std": round(sub["pm_rmse"].std(ddof=1), 3),
            "pm_mae_mean": round(sub["pm_mae"].mean(), 3),
            "pm_maxae_mean": round(sub["pm_maxae"].mean(), 3), "pm_maxae_std": round(sub["pm_maxae"].std(ddof=1), 3),
            "mean4_rmse_mean": round(sub["mean4_rmse"].mean(), 3), "mean4_rmse_std": round(sub["mean4_rmse"].std(ddof=1), 3),
            "mean4_maxae_mean": round(sub["mean4_maxae"].mean(), 3),
            "winding_maxae_mean": round(sub["winding_maxae"].mean(), 3),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(os.path.join(STEP_B_DIR, "benchmark_5seed_full.csv"), index=False)

    # Significance tests: PhysDG_StdREx_0p02 vs BlackBoxLSTM & BlackBoxTCN
    stat_rows = []
    for mb in ["BlackBoxLSTM", "BlackBoxTCN"]:
        for ma in ["PhysDG_StdREx_0p02", "PhysSemi_Only"]:
            sa = rdf[rdf["config"] == ma].sort_values("seed")
            sb = rdf[rdf["config"] == mb].sort_values("seed")
            for met in ["pm_rmse", "pm_maxae", "mean4_rmse", "mean4_maxae", "winding_maxae"]:
                av, bv = sa[met].values, sb[met].values
                _, pt = stats.ttest_rel(av, bv)
                try: _, pw = stats.wilcoxon(av, bv)
                except Exception: pw = float("nan")
                stat_rows.append({"level": f"seed_n{len(sa)}", "metric": met, "model_a": ma, "model_b": mb,
                                  "mean_a": round(float(av.mean()), 3), "mean_b": round(float(bv.mean()), 3),
                                  "diff": round(float((av - bv).mean()), 3), "t_p": round(float(pt), 5), "w_p": round(float(pw), 5)})
            pa = ppdf[ppdf["config"] == ma].sort_values(["seed", "profile_id"])
            pb = ppdf[ppdf["config"] == mb].sort_values(["seed", "profile_id"])
            for met in ["pm_rmse", "pm_maxae"]:
                av, bv = pa[met].values, pb[met].values
                _, pt = stats.ttest_rel(av, bv)
                try: _, pw = stats.wilcoxon(av, bv)
                except Exception: pw = float("nan")
                stat_rows.append({"level": f"prof_seed_n{len(pa)}", "metric": met, "model_a": ma, "model_b": mb,
                                  "mean_a": round(float(av.mean()), 3), "mean_b": round(float(bv.mean()), 3),
                                  "diff": round(float((av - bv).mean()), 3), "t_p": round(float(pt), 6), "w_p": round(float(pw), 6)})
    pd.DataFrame(stat_rows).to_csv(os.path.join(STEP_B_DIR, "significance_vs_lstm_tcn.csv"), index=False)

    # Merged LODO
    lodo_full = pd.concat([
        pd.read_csv(os.path.join(STEP_A_DIR, "lodo_results.csv")),
        pd.read_csv(os.path.join(STEP_B_DIR, "lodo_lstm.csv")),
        pd.read_csv(os.path.join(STEP_B_DIR, "lodo_tcn.csv")),
    ], ignore_index=True).sort_values(["target_domain", "config"])
    lodo_full.to_csv(os.path.join(STEP_B_DIR, "lodo_full.csv"), index=False)

    # Merged Track A
    tracka_b = pd.concat([
        pd.read_csv(os.path.join(STEP_B_DIR, "tracka_lstm.csv")),
        pd.read_csv(os.path.join(STEP_B_DIR, "tracka_tcn.csv")),
    ], ignore_index=True)
    tracka_b.to_csv(os.path.join(STEP_B_DIR, "tracka_lstm_tcn.csv"), index=False)

    # Robustness summary for LSTM & TCN
    rob_b = pd.concat([
        pd.read_csv(os.path.join(STEP_B_DIR, "robust_lstm.csv")),
        pd.read_csv(os.path.join(STEP_B_DIR, "robust_tcn.csv")),
    ], ignore_index=True)
    agg_b = []
    for sc in rob_b["scenario"].unique():
        for cfg in rob_b["config"].unique():
            sub = rob_b[(rob_b["scenario"] == sc) & (rob_b["config"] == cfg)]
            csub = rob_b[(rob_b["scenario"] == "clean") & (rob_b["config"] == cfg)]
            agg_b.append({
                "scenario": sc, "config": cfg, "n_seeds": len(sub),
                "pm_rmse_mean": round(sub["pm_rmse"].mean(), 3),
                "pm_rmse_std": round(sub["pm_rmse"].std(ddof=1), 3),
                "pm_rmse_delta": round(sub["pm_rmse"].mean() - csub["pm_rmse"].mean(), 3),
                "pm_maxae_mean": round(sub["pm_maxae"].mean(), 3),
                "mean4_rmse_mean": round(sub["mean4_rmse"].mean(), 3),
                "winding_maxae_mean": round(sub["winding_maxae"].mean(), 3),
            })
    pd.DataFrame(agg_b).to_csv(os.path.join(STEP_B_DIR, "robust_lstm_tcn_summary.csv"), index=False)

    for fn in ["benchmark_5seed_full.csv", "tracka_lstm_tcn.csv", "lodo_full.csv", "significance_vs_lstm_tcn.csv", "robust_lstm_tcn_summary.csv"]:
        print(f"\n================ {fn} ================")
        print(pd.read_csv(os.path.join(STEP_B_DIR, fn)).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["lstm", "tcn", "summarize"])
    parser.add_argument("--csv-path", type=str, default="/kaggle/input/electric-motor-temperature/measures_v2.csv")
    parser.add_argument("--splits-path", type=str, default=os.path.join(REPO_ROOT, "configs", "splits.json"))
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model == "summarize":
        run_summarize()
    else:
        run_model_suite(args.model, args.csv_path, args.splits_path, device)


if __name__ == "__main__":
    main()
