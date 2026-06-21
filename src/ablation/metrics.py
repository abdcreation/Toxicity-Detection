"""
Extended metric computation for publication-ready evaluation.

Provides discrimination (ROC-AUC, PR-AUC, MCC), calibration (ECE, Brier),
operating-point (sensitivity@specificity), and activity-cliff robustness metrics.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    average_precision_score,
    matthews_corrcoef,
    brier_score_loss,
    roc_curve,
)


# ────────────────────────────────────────────────────────────────────────
# Core metric bundle
# ────────────────────────────────────────────────────────────────────────

def compute_full_metrics(y_true, y_proba, threshold=0.5):
    """Return *all* discrimination + calibration + operating-point metrics.

    Returns
    -------
    dict  with keys:
        accuracy, precision, recall, f1, roc_auc, pr_auc, balanced_acc, mcc,
        sensitivity, specificity,
        ece_10, ece_20, brier,
        sens_at_spec90, spec_at_sens80
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        # ── discrimination ──
        "accuracy":     accuracy_score(y_true, y_pred),
        "precision":    precision_score(y_true, y_pred, zero_division=0),
        "recall":       recall_score(y_true, y_pred, zero_division=0),
        "f1":           f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":      roc_auc_score(y_true, y_proba),
        "pr_auc":       average_precision_score(y_true, y_proba),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "mcc":          matthews_corrcoef(y_true, y_pred),
        "sensitivity":  sensitivity,
        "specificity":  specificity,
        # ── calibration ──
        "ece_10":       compute_ece(y_true, y_proba, n_bins=10),
        "ece_20":       compute_ece(y_true, y_proba, n_bins=20),
        "brier":        brier_score_loss(y_true, y_proba),
        # ── operating point ──
        "sens_at_spec90": sensitivity_at_specificity(y_true, y_proba, 0.90),
        "spec_at_sens80": specificity_at_sensitivity(y_true, y_proba, 0.80),
    }


# ────────────────────────────────────────────────────────────────────────
# Calibration
# ────────────────────────────────────────────────────────────────────────

def compute_ece(y_true, y_proba, n_bins=10):
    """Expected Calibration Error (equal-width bins)."""
    y_true = np.asarray(y_true, dtype=float)
    y_proba = np.asarray(y_proba, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_proba > lo) & (y_proba <= hi)
        if lo == 0.0:                       # include 0.0 in first bin
            mask = (y_proba >= lo) & (y_proba <= hi)
        n_bin = mask.sum()
        if n_bin == 0:
            continue
        bin_acc  = y_true[mask].mean()
        bin_conf = y_proba[mask].mean()
        ece += (n_bin / len(y_true)) * abs(bin_acc - bin_conf)
    return float(ece)


# ────────────────────────────────────────────────────────────────────────
# Threshold tuning
# ────────────────────────────────────────────────────────────────────────

def optimal_threshold(y_true, y_proba, method="youden"):
    """Find best classification threshold.

    Parameters
    ----------
    method : str  ``'youden'`` (maximise TPR-FPR) or ``'f1'`` (maximise F1).
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    if method == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        j = tpr - fpr
        best = np.argmax(j)
        return float(thresholds[best])

    if method == "f1":
        best_t, best_f1 = 0.5, 0.0
        for t in np.linspace(0.05, 0.95, 181):
            f = f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_t = t
        return float(best_t)

    raise ValueError(f"Unknown method: {method}")


# ────────────────────────────────────────────────────────────────────────
# Operating-point metrics
# ────────────────────────────────────────────────────────────────────────

def sensitivity_at_specificity(y_true, y_proba, target_spec=0.90):
    """Highest sensitivity where specificity >= *target_spec*."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    specs = 1 - fpr
    valid = specs >= target_spec
    return float(tpr[valid].max()) if valid.any() else 0.0


def specificity_at_sensitivity(y_true, y_proba, target_sens=0.80):
    """Highest specificity where sensitivity >= *target_sens*."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    specs = 1 - fpr
    valid = tpr >= target_sens
    return float(specs[valid].max()) if valid.any() else 0.0


# ────────────────────────────────────────────────────────────────────────
# Reliability diagram
# ────────────────────────────────────────────────────────────────────────

def reliability_diagram(y_true, y_proba, n_bins=10, ax=None, label=None,
                        color=None):
    """Plot a calibration / reliability diagram.

    Returns the matplotlib Axes so multiple models can be overlaid.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    y_true  = np.asarray(y_true, dtype=float)
    y_proba = np.asarray(y_proba, dtype=float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    accs, confs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_proba > lo) & (y_proba <= hi)
        if lo == 0.0:
            mask = (y_proba >= lo) & (y_proba <= hi)
        if mask.sum() == 0:
            accs.append(np.nan)
            confs.append(np.nan)
            continue
        accs.append(y_true[mask].mean())
        confs.append(y_proba[mask].mean())

    accs  = np.array(accs)
    confs = np.array(confs)
    valid = ~np.isnan(accs)

    kwargs = {"marker": "o", "markersize": 6}
    if label:
        kwargs["label"] = label
    if color:
        kwargs["color"] = color

    ax.plot(confs[valid], accs[valid], **kwargs)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability Diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


# ────────────────────────────────────────────────────────────────────────
# Activity-cliff robustness
# ────────────────────────────────────────────────────────────────────────

def activity_cliff_metrics(y_true, y_proba, X_sparse,
                           sim_threshold=0.85, max_pairs=5000,
                           pred_threshold=0.5):
    """Activity-cliff robustness metrics.

    A *cliff pair* is two compounds with Tanimoto(fp_i, fp_j) >= sim_threshold
    and opposite labels.  We measure how often the model correctly classifies
    the positive member of each cliff pair (cliff recall) and both members
    (cliff accuracy).

    Parameters
    ----------
    X_sparse : ndarray, shape (n, sparse_dim)
        Sparse fingerprint features (will be binarised with >0).
    sim_threshold : float
        Minimum Tanimoto similarity for a cliff pair.
    max_pairs : int
        Maximum cross-class pairs to sample (for speed).
    """
    y_true  = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    X_bin = (X_sparse > 0).astype(np.float32)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {"cliff_count": 0, "cliff_recall": float("nan"),
                "cliff_accuracy": float("nan")}

    rng = np.random.RandomState(42)
    n_sample = min(max_pairs, len(pos_idx) * len(neg_idx))
    sp = rng.choice(pos_idx, n_sample, replace=True)
    sn = rng.choice(neg_idx, n_sample, replace=True)

    # ── vectorised Tanimoto ──
    # dot products for intersection
    intersections = np.einsum("ij,ij->i",  X_bin[sp], X_bin[sn])
    sums_p        = X_bin[sp].sum(axis=1)
    sums_n        = X_bin[sn].sum(axis=1)
    unions        = sums_p + sums_n - intersections
    valid_union   = unions > 0
    tanimoto      = np.zeros(n_sample)
    tanimoto[valid_union] = intersections[valid_union] / unions[valid_union]

    cliff_mask = tanimoto >= sim_threshold
    cliff_pos  = sp[cliff_mask]
    cliff_neg  = sn[cliff_mask]
    n_cliffs   = cliff_mask.sum()

    if n_cliffs == 0:
        return {"cliff_count": 0, "cliff_recall": float("nan"),
                "cliff_accuracy": float("nan")}

    y_pred = (y_proba >= pred_threshold).astype(int)

    cliff_recall = (y_pred[cliff_pos] == 1).mean()
    cliff_acc    = ((y_pred[cliff_pos] == 1) & (y_pred[cliff_neg] == 0)).mean()

    return {
        "cliff_count":    int(n_cliffs),
        "cliff_recall":   float(cliff_recall),
        "cliff_accuracy": float(cliff_acc),
    }
