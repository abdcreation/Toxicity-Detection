"""
Ablation study framework for KAN toxicity prediction.

Modules:
    configs           — Shared hyperparameters and model configurations
    models            — All 9 model variants with identical interfaces
    metrics           — Extended metric computation (PR-AUC, MCC, ECE, Brier, cliff robustness)
    statistical_tests — Paired Wilcoxon, DeLong, effect sizes
    run_ablation      — Main runner: trains all models, exports results
"""
