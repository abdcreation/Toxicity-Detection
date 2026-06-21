"""
Statistical significance testing for ablation studies.

Provides paired Wilcoxon, DeLong (ROC-AUC comparison), and effect-size
measures required by reviewers at ML / bioinformatics venues.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ────────────────────────────────────────────────────────────────────────
# Paired tests (fold-level)
# ────────────────────────────────────────────────────────────────────────

def paired_wilcoxon_test(vals_a, vals_b):
    """Two-sided Wilcoxon signed-rank test on fold-level metric values.

    Returns dict with ``statistic`` and ``p_value``.
    Falls back gracefully when n_folds < 5.
    """
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)

    if len(a) < 5 or np.allclose(a, b):
        return {"statistic": float("nan"), "p_value": float("nan")}

    try:
        stat, p = stats.wilcoxon(a, b, alternative="two-sided")
    except ValueError:
        return {"statistic": float("nan"), "p_value": float("nan")}
    return {"statistic": float(stat), "p_value": float(p)}


def paired_t_test(vals_a, vals_b):
    """Paired t-test (use when normality can be assumed)."""
    stat, p = stats.ttest_rel(vals_a, vals_b)
    return {"statistic": float(stat), "p_value": float(p)}


# ────────────────────────────────────────────────────────────────────────
# Effect-size measures
# ────────────────────────────────────────────────────────────────────────

def cohens_d(vals_a, vals_b):
    """Cohen's d for paired samples."""
    diff = np.asarray(vals_a) - np.asarray(vals_b)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 1e-12 else 0.0


def cliffs_delta(vals_a, vals_b):
    """Cliff's delta (non-parametric ordinal effect size)."""
    a = np.asarray(vals_a)
    b = np.asarray(vals_b)
    count = 0
    for ai in a:
        for bi in b:
            if ai > bi:
                count += 1
            elif ai < bi:
                count -= 1
    return float(count / (len(a) * len(b)))


def interpret_effect_size(d_abs):
    """Thresholds following Sawilowsky (2009)."""
    d_abs = abs(d_abs)
    if d_abs < 0.2:
        return "negligible"
    if d_abs < 0.5:
        return "small"
    if d_abs < 0.8:
        return "medium"
    return "large"


# ────────────────────────────────────────────────────────────────────────
# DeLong test (ROC-AUC comparison)
# ────────────────────────────────────────────────────────────────────────

def delong_test(y_true, proba_a, proba_b):
    """DeLong test for comparing two correlated ROC-AUC values.

    Based on DeLong et al. (1988) *Biometrics* with the fast algorithm
    of Sun & Xu (2014).  O(m·n) where m = #positives, n = #negatives.

    Returns
    -------
    dict  with ``z_stat``, ``p_value``, ``auc_a``, ``auc_b``.
    """
    y  = np.asarray(y_true, dtype=int)
    pa = np.asarray(proba_a, dtype=float)
    pb = np.asarray(proba_b, dtype=float)

    pos = y == 1
    neg = y == 0
    m   = pos.sum()
    n   = neg.sum()

    if m == 0 or n == 0:
        return {"z_stat": float("nan"), "p_value": float("nan"),
                "auc_a": float("nan"), "auc_b": float("nan")}

    pa_pos, pa_neg = pa[pos], pa[neg]
    pb_pos, pb_neg = pb[pos], pb[neg]

    # Placement values  V_{10}: for each positive, fraction of negatives
    # ranked below it (ties → 0.5).
    def placement(p_pos, p_neg):
        v = np.array([(p_pos[i] > p_neg).mean() +
                       0.5 * (p_pos[i] == p_neg).mean()
                       for i in range(len(p_pos))])
        return v

    v10_a = placement(pa_pos, pa_neg)
    v10_b = placement(pb_pos, pb_neg)
    v01_a = placement(pa_neg, pa_pos)   # symmetric role
    v01_b = placement(pb_neg, pb_pos)

    auc_a = v10_a.mean()
    auc_b = v10_b.mean()

    # 2×2 covariance matrices
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))

    S = s10 / m + s01 / n          # combined variance-covariance

    diff = auc_a - auc_b
    var  = S[0, 0] + S[1, 1] - 2 * S[0, 1]

    if var <= 0:
        return {"z_stat": float("nan"), "p_value": float("nan"),
                "auc_a": float(auc_a), "auc_b": float(auc_b)}

    z = diff / np.sqrt(var)
    p = 2.0 * stats.norm.sf(abs(z))

    return {"z_stat": float(z), "p_value": float(p),
            "auc_a": float(auc_a), "auc_b": float(auc_b)}


# ────────────────────────────────────────────────────────────────────────
# Pairwise significance table
# ────────────────────────────────────────────────────────────────────────

def generate_pairwise_table(
    all_results: dict,
    reference_model: str = "DualEncoderFourierKAN",
    metrics_to_test: list | None = None,
):
    """Compare every model to *reference_model* across several metrics.

    Parameters
    ----------
    all_results : dict[str, list[dict]]
        ``{model_name: [fold_0_metrics, fold_1_metrics, …]}``
    reference_model : str
        Key in *all_results* used as the baseline.
    metrics_to_test : list[str]
        Metric keys to test.  Defaults to
        ``['pr_auc', 'roc_auc', 'f1', 'mcc', 'brier', 'ece_10']``.

    Returns
    -------
    pd.DataFrame  with columns:
        reference, model, metric, ref_mean, ref_std, model_mean, model_std,
        delta, wilcoxon_p, ttest_p, cohens_d, cliffs_delta, effect_interp,
        sig_005, sig_001
    """
    if metrics_to_test is None:
        metrics_to_test = ["pr_auc", "roc_auc", "f1", "mcc", "brier", "ece_10"]

    ref = all_results[reference_model]

    rows = []
    for model_name, folds in all_results.items():
        if model_name == reference_model:
            continue
        for metric in metrics_to_test:
            ref_vals   = np.array([f[metric] for f in ref])
            model_vals = np.array([f[metric] for f in folds])

            wilc  = paired_wilcoxon_test(ref_vals, model_vals)
            ttest = paired_t_test(ref_vals, model_vals)
            cd    = cohens_d(ref_vals, model_vals)
            cliff = cliffs_delta(ref_vals, model_vals)

            rows.append({
                "reference":    reference_model,
                "model":        model_name,
                "metric":       metric,
                "ref_mean":     float(ref_vals.mean()),
                "ref_std":      float(ref_vals.std()),
                "model_mean":   float(model_vals.mean()),
                "model_std":    float(model_vals.std()),
                "delta":        float(ref_vals.mean() - model_vals.mean()),
                "wilcoxon_p":   wilc["p_value"],
                "ttest_p":      ttest["p_value"],
                "cohens_d":     cd,
                "cliffs_delta": cliff,
                "effect_interp": interpret_effect_size(cd),
                "sig_005":      (wilc["p_value"] < 0.05)
                                if not np.isnan(wilc["p_value"]) else False,
                "sig_001":      (wilc["p_value"] < 0.01)
                                if not np.isnan(wilc["p_value"]) else False,
            })

    return pd.DataFrame(rows)
