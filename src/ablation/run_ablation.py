#!/usr/bin/env python3
"""
Full Ablation Study Runner for KAN Toxicity Prediction.

Usage (from the ```` directory):
    python ablation/run_ablation.py                     # full 5-fold CV
    python ablation/run_ablation.py --quick              # 1-fold smoke test
    python ablation/run_ablation.py --models SingleMLP DualEncoderFourierKAN

Outputs are saved to ``ablation/results/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

# ── make same-directory imports work when run as a script ──
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from configs import TRAIN_CONFIG, MODEL_CONFIGS, SURGICAL_CONFIGS, MODEL_DISPLAY_NAMES
from models import MODEL_REGISTRY, SURGICAL_MODELS, DualEncoderFourierKAN, EarlyFusionFourierKAN
from metrics import (
    compute_full_metrics,
    optimal_threshold,
    reliability_diagram,
    activity_cliff_metrics,
)
from statistical_tests import generate_pairwise_table, delong_test


# ════════════════════════════════════════════════════════════════════════
#  Data helpers
# ════════════════════════════════════════════════════════════════════════

def find_data_root():
    """Try common relative paths to locate the ``data/`` folder."""
    candidates = [
        os.path.join(_HERE, "..", "..", "data"),   # ablation → project/data
        os.path.join(_HERE, "..", "data"),          # data (unlikely)
        "data",                                     # cwd/data
    ]
    for c in candidates:
        if os.path.isdir(c):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "Cannot locate data/ directory. Pass --data-root explicitly.")



def load_data(data_root: str, assay: str = "NR.AhR"):
    train_path = os.path.join(data_root, f"S_{assay}_tr.csv")
    test_path  = os.path.join(data_root, f"S_{assay}_te.csv")

    print(f"[DATA] Loading training data from {train_path}")
    raw = pd.read_csv(train_path).values
    y_full = (raw[:, -1] == 1).astype(int)
    X_raw  = np.maximum(raw[:, :-1], 0)            # clip SMOTE negatives

    print(f"    Shape: {X_raw.shape}, pos/neg = {y_full.sum()}/{(1-y_full).sum()}")

    print(f"[DATA] Loading test data from {test_path}")
    raw_te = pd.read_csv(test_path).values
    y_test = (raw_te[:, -1] == 1).astype(int)
    X_test = np.maximum(raw_te[:, :-1], 0)

    return X_raw, y_full, X_test, y_test


def preprocess_fold(X_raw, y_full, tr_idx, val_idx, dense_end=801):
    """Per-fold preprocessing (no leakage)."""
    Xd_tr = X_raw[tr_idx, :dense_end]
    Xd_va = X_raw[val_idx, :dense_end]
    Xs_tr = X_raw[tr_idx, dense_end:]
    Xs_va = X_raw[val_idx, dense_end:]

    scaler = MinMaxScaler()
    Xd_tr = scaler.fit_transform(Xd_tr)
    Xd_va = scaler.transform(Xd_va)
    Xs_tr = np.log1p(Xs_tr)
    Xs_va = np.log1p(Xs_va)

    X_tr = np.hstack([Xd_tr, Xs_tr])
    X_va = np.hstack([Xd_va, Xs_va])
    return X_tr, X_va, y_full[tr_idx], y_full[val_idx], Xs_va


# ════════════════════════════════════════════════════════════════════════
#  Training
# ════════════════════════════════════════════════════════════════════════

def train_one_fold(model, X_train, y_train, X_val, y_val, device, cfg,
                   use_pos_weight=True):
    """Train one CV fold. Returns (elapsed_secs, val_probabilities)."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=3)

    if use_pos_weight:
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        pw = torch.tensor([n_neg / max(n_pos, 1)], device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        crit = nn.BCEWithLogitsLoss()

    Xt = torch.from_numpy(X_train).float().to(device)
    yt = torch.from_numpy(y_train).float().view(-1, 1).to(device)
    Xv = torch.from_numpy(X_val).float().to(device)
    yv = torch.from_numpy(y_val).float().view(-1, 1).to(device)

    best_val  = float("inf")
    best_state = None
    patience_ctr = 0
    bs = cfg["batch_size"]
    t0 = time.time()

    for epoch in range(cfg["epochs"]):
        idx = torch.randperm(len(Xt))
        Xt, yt = Xt[idx], yt[idx]

        ep_loss, n_batch = 0.0, 0
        for i in range(0, len(Xt), bs):
            xb, yb = Xt[i:i+bs], yt[i:i+bs]
            opt.zero_grad()
            loss = crit(model(xb), yb)
            if hasattr(model, "get_regularization_loss"):
                loss = loss + model.get_regularization_loss()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            n_batch += 1
        ep_loss /= max(n_batch, 1)

        model.eval()
        with torch.no_grad():
            vl = crit(model(Xv), yv).item()
        model.train()
        sched.step(vl)

        if vl < best_val - 1e-4:
            best_val = vl
            patience_ctr = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
        if patience_ctr >= cfg["patience"]:
            break

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(Xv)).cpu().numpy().flatten()
    return elapsed, probs


# ════════════════════════════════════════════════════════════════════════
#  Main ablation
# ════════════════════════════════════════════════════════════════════════

def run_main_ablation(models_to_run, splits, X_raw, y_full, device, cfg):
    """Run every model on every fold. Returns nested dict of fold metrics."""
    all_results = {}      # model → [fold_metrics, …]
    all_proba   = {}
    all_ytrue   = {}

    for name, Cls in models_to_run.items():
        print(f"\n{'-'*60}\n[MODEL] {name}\n{'-'*60}")
        folds_m, folds_p, folds_y = [], [], []

        for fi, (tr, va) in enumerate(splits):
            torch.manual_seed(cfg["seed"] + fi)
            np.random.seed(cfg["seed"] + fi)

            X_tr, X_va, y_tr, y_va, Xs_va = preprocess_fold(
                X_raw, y_full, tr, va, cfg["dense_end"])

            model = Cls().to(device)
            elapsed, probs = train_one_fold(
                model, X_tr, y_tr, X_va, y_va, device, cfg)

            m  = compute_full_metrics(y_va, probs, 0.5)
            ot = optimal_threshold(y_va, probs, "youden")
            mo = compute_full_metrics(y_va, probs, ot)
            for k, v in mo.items():
                m[f"opt_{k}"] = v
            m["opt_threshold"] = ot

            cliff = activity_cliff_metrics(y_va, probs, Xs_va)
            for k, v in cliff.items():
                m[f"cliff_{k}"] = v

            m["training_time"] = elapsed
            m["fold"] = fi + 1
            m["model"] = name

            folds_m.append(m)
            folds_p.append(probs)
            folds_y.append(y_va)

            print(f"  fold {fi+1}  ROC={m['roc_auc']:.4f}  "
                  f"PR={m['pr_auc']:.4f}  F1={m['f1']:.4f}  "
                  f"MCC={m['mcc']:.4f}  ECE={m['ece_10']:.4f}  "
                  f"Brier={m['brier']:.4f}  t={elapsed:.1f}s")

        all_results[name] = folds_m
        all_proba[name]   = folds_p
        all_ytrue[name]   = folds_y

    return all_results, all_proba, all_ytrue


# ════════════════════════════════════════════════════════════════════════
#  Surgical ablations
# ════════════════════════════════════════════════════════════════════════

def run_surgical_ablations(splits, X_raw, y_full, device, cfg):
    """K_f sweep, residual toggle, pos_weight toggle, early/late fusion."""
    rows = []

    # ── K_f sweep ──
    for kf in SURGICAL_CONFIGS["kf_sweep"]:
        print(f"  surgical: K_f={kf}")
        for fi, (tr, va) in enumerate(splits):
            torch.manual_seed(cfg["seed"] + fi)
            np.random.seed(cfg["seed"] + fi)
            X_tr, X_va, y_tr, y_va, Xs_va = preprocess_fold(
                X_raw, y_full, tr, va, cfg["dense_end"])
            model = DualEncoderFourierKAN(fourier_terms=kf).to(device)
            _, probs = train_one_fold(model, X_tr, y_tr, X_va, y_va,
                                      device, cfg)
            m = compute_full_metrics(y_va, probs, 0.5)
            m.update({"ablation": "kf_sweep", "value": kf,
                      "fold": fi+1})
            rows.append(m)

    # ── No residual ──
    for res in [True, False]:
        tag = f"residual={res}"
        print(f"  surgical: {tag}")
        for fi, (tr, va) in enumerate(splits):
            torch.manual_seed(cfg["seed"] + fi)
            np.random.seed(cfg["seed"] + fi)
            X_tr, X_va, y_tr, y_va, _ = preprocess_fold(
                X_raw, y_full, tr, va, cfg["dense_end"])
            model = DualEncoderFourierKAN(use_residual=res).to(device)
            _, probs = train_one_fold(model, X_tr, y_tr, X_va, y_va,
                                      device, cfg)
            m = compute_full_metrics(y_va, probs, 0.5)
            m.update({"ablation": "residual", "value": res, "fold": fi+1})
            rows.append(m)

    # ── pos_weight toggle ──
    for pw in [True, False]:
        tag = f"pos_weight={pw}"
        print(f"  surgical: {tag}")
        for fi, (tr, va) in enumerate(splits):
            torch.manual_seed(cfg["seed"] + fi)
            np.random.seed(cfg["seed"] + fi)
            X_tr, X_va, y_tr, y_va, _ = preprocess_fold(
                X_raw, y_full, tr, va, cfg["dense_end"])
            model = DualEncoderFourierKAN().to(device)
            _, probs = train_one_fold(model, X_tr, y_tr, X_va, y_va,
                                      device, cfg, use_pos_weight=pw)
            m = compute_full_metrics(y_va, probs, 0.5)
            m.update({"ablation": "pos_weight", "value": pw, "fold": fi+1})
            rows.append(m)

    # ── Early vs Late fusion ──
    for timing, Cls in [("late", DualEncoderFourierKAN),
                        ("early", EarlyFusionFourierKAN)]:
        print(f"  surgical: fusion_timing={timing}")
        for fi, (tr, va) in enumerate(splits):
            torch.manual_seed(cfg["seed"] + fi)
            np.random.seed(cfg["seed"] + fi)
            X_tr, X_va, y_tr, y_va, _ = preprocess_fold(
                X_raw, y_full, tr, va, cfg["dense_end"])
            model = Cls().to(device)
            _, probs = train_one_fold(model, X_tr, y_tr, X_va, y_va,
                                      device, cfg)
            m = compute_full_metrics(y_va, probs, 0.5)
            m.update({"ablation": "fusion_timing", "value": timing,
                      "fold": fi+1})
            rows.append(m)

    # ── M (wavelet terms) sweep ──
    for M in SURGICAL_CONFIGS["M_sweep"]:
        print(f"  surgical: wavelet_terms={M}")
        for fi, (tr, va) in enumerate(splits):
            torch.manual_seed(cfg["seed"] + fi)
            np.random.seed(cfg["seed"] + fi)
            X_tr, X_va, y_tr, y_va, _ = preprocess_fold(
                X_raw, y_full, tr, va, cfg["dense_end"])
            from models import DualEncoderHybridKAN
            model = DualEncoderHybridKAN(wavelet_terms=M).to(device)
            _, probs = train_one_fold(model, X_tr, y_tr, X_va, y_va,
                                      device, cfg)
            m = compute_full_metrics(y_va, probs, 0.5)
            m.update({"ablation": "M_sweep", "value": M, "fold": fi+1})
            rows.append(m)

    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════
#  Export helpers
# ════════════════════════════════════════════════════════════════════════

def build_summary_table(all_results):
    """Mean ± std across folds for every model × every metric."""
    PRIMARY = [
        "roc_auc", "pr_auc", "f1", "mcc", "balanced_acc",
        "precision", "recall", "sensitivity", "specificity",
        "ece_10", "ece_20", "brier",
        "sens_at_spec90", "spec_at_sens80",
        "opt_roc_auc", "opt_pr_auc", "opt_f1", "opt_mcc", "opt_threshold",
        "cliff_count", "cliff_recall", "cliff_accuracy",
        "training_time",
    ]
    rows = []
    for model, folds in all_results.items():
        row = {"model": model}
        for metric in PRIMARY:
            vals = [f.get(metric, float("nan")) for f in folds]
            vals = [v for v in vals if not (isinstance(v, float)
                                            and np.isnan(v))]
            if vals:
                row[f"{metric}_mean"] = np.mean(vals)
                row[f"{metric}_std"]  = np.std(vals)
            else:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"]  = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def make_paper_table_latex(summary_df):
    """Generate a LaTeX-formatted table for the paper."""
    cols = ["roc_auc", "pr_auc", "f1", "mcc", "ece_10", "brier"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation results on Tox21 NR-AhR (5-fold Stratified CV, mean $\pm$ std).}",
        r"\label{tab:ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        "Model & " + " & ".join(c.replace("_", r"\_").upper() for c in cols)
            + r" \\",
        r"\midrule",
    ]
    for _, r in summary_df.iterrows():
        name = MODEL_DISPLAY_NAMES.get(r["model"], r["model"])
        cells = []
        for c in cols:
            m = r.get(f"{c}_mean", float("nan"))
            s = r.get(f"{c}_std",  float("nan"))
            if np.isnan(m):
                cells.append("--")
            else:
                cells.append(f"{m:.4f} $\\pm$ {s:.4f}")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def plot_reliability_diagrams(all_proba, all_ytrue, outpath):
    """One reliability diagram overlaying all models."""
    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = plt.colormaps.get_cmap("tab10")
    for i, (name, probas) in enumerate(all_proba.items()):
        # concatenate across folds
        p = np.concatenate(probas)
        y = np.concatenate(all_ytrue[name])
        reliability_diagram(y, p, n_bins=10, ax=ax,
                            label=MODEL_DISPLAY_NAMES.get(name, name),
                            color=cmap(i % 10))
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {outpath}")


def plot_metric_comparison(summary_df, outpath, metrics=None):
    """Grouped bar chart comparing models on key metrics."""
    if metrics is None:
        metrics = ["roc_auc", "pr_auc", "f1", "mcc"]
    n_models = len(summary_df)
    n_met    = len(metrics)
    x = np.arange(n_models)
    w = 0.8 / n_met
    fig, ax = plt.subplots(figsize=(max(12, n_models * 1.2), 6))

    cmap = plt.colormaps.get_cmap("Set2")
    for j, met in enumerate(metrics):
        means = summary_df[f"{met}_mean"].values
        stds  = summary_df[f"{met}_std"].values
        ax.bar(x + j * w, means, w, yerr=stds, label=met.upper(),
               color=cmap(j), alpha=0.85, capsize=3)

    ax.set_xticks(x + w * (n_met - 1) / 2)
    labels = [MODEL_DISPLAY_NAMES.get(m, m)
              for m in summary_df["model"]]
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("Ablation: Key Metrics Comparison (mean ± std)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {outpath}")


# ════════════════════════════════════════════════════════════════════════
#  CLI entry point
# ════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="KAN ablation study runner")
    p.add_argument("--quick", action="store_true",
                   help="Run only 1 fold for a smoke test")
    p.add_argument("--models", nargs="*", default=None,
                   help="Subset of MODEL_REGISTRY keys to run")
    p.add_argument("--data-root", default=None,
                   help="Path to data/ directory")
    p.add_argument("--skip-surgical", action="store_true",
                   help="Skip surgical ablations")
    p.add_argument("--assay", default="NR.AhR")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = TRAIN_CONFIG.copy()
    cfg["assay"] = args.assay

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CFG] Device: {device}")
    print(f"[CFG] PyTorch: {torch.__version__}")

    # -- Data --
    data_root = args.data_root or find_data_root()
    X_raw, y_full, X_test, y_test = load_data(data_root, cfg["assay"])

    # -- Splits (CACHED — identical for every model) --
    skf = StratifiedKFold(n_splits=cfg["n_splits"], shuffle=True,
                          random_state=cfg["seed"])
    all_splits = list(skf.split(X_raw[:, :cfg["dense_end"]], y_full))
    n_folds = 1 if args.quick else cfg["n_splits"]
    splits  = all_splits[:n_folds]

    # ── Select models ──
    if args.models:
        models = {k: v for k, v in MODEL_REGISTRY.items() if k in args.models}
    else:
        models = MODEL_REGISTRY

    print(f"\n{'='*60}")
    print(f"  ABLATION:  {n_folds} folds x {len(models)} models")
    print(f"{'='*60}")

    # ── Results dir ──
    results_dir = os.path.join(_HERE, "results")
    os.makedirs(results_dir, exist_ok=True)

    # ── Main ablation ──
    all_results, all_proba, all_ytrue = run_main_ablation(
        models, splits, X_raw, y_full, device, cfg)

    # ── Fold-level CSV ──
    fold_rows = [m for folds in all_results.values() for m in folds]
    fold_df = pd.DataFrame(fold_rows)
    fold_csv = os.path.join(results_dir, "fold_metrics.csv")
    fold_df.to_csv(fold_csv, index=False)
    print(f"\n[OK] Fold metrics  -> {fold_csv}")

    # ── Summary table ──
    summary_df = build_summary_table(all_results)
    summary_csv = os.path.join(results_dir, "summary_table.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"[OK] Summary table -> {summary_csv}")

    # ── Pairwise significance tests ──
    if "DualEncoderFourierKAN" in all_results and len(all_results) > 1:
        pw_df = generate_pairwise_table(all_results, "DualEncoderFourierKAN")
        pw_csv = os.path.join(results_dir, "pairwise_tests.csv")
        pw_df.to_csv(pw_csv, index=False)
        print(f"[OK] Pairwise tests -> {pw_csv}")

    # ── LaTeX paper table ──
    latex = make_paper_table_latex(summary_df)
    tex_path = os.path.join(results_dir, "paper_table.tex")
    with open(tex_path, "w") as f:
        f.write(latex)
    print(f"[OK] Paper table   -> {tex_path}")

    # ── Plots ──
    plot_reliability_diagrams(
        all_proba, all_ytrue,
        os.path.join(results_dir, "reliability_diagrams.png"))
    plot_metric_comparison(
        summary_df,
        os.path.join(results_dir, "metric_comparison.png"))

    # ── Surgical ablations ──
    if not args.skip_surgical:
        print(f"\n{'='*60}")
        print(f"  SURGICAL ABLATIONS")
        print(f"{'='*60}")
        surg_df = run_surgical_ablations(
            splits, X_raw, y_full, device, cfg)
        surg_csv = os.path.join(results_dir, "surgical_ablation.csv")
        surg_df.to_csv(surg_csv, index=False)
        print(f"[OK] Surgical      -> {surg_csv}")

    # ── Console summary ──
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    key_cols = ["model"]
    for c in ["roc_auc_mean", "pr_auc_mean", "f1_mean", "mcc_mean",
              "ece_10_mean", "brier_mean"]:
        if c in summary_df.columns:
            key_cols.append(c)
    print(summary_df[key_cols].round(4).to_string(index=False))
    print(f"\n[DIR] All outputs saved in: {os.path.abspath(results_dir)}")
    print("Done!")


if __name__ == "__main__":
    main()
