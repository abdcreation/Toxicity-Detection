"""
Shared configuration for the ablation study.
All models use IDENTICAL training hyper-parameters for fair comparison.
"""

# ── Training (locked across all models) ────────────────────────────────
TRAIN_CONFIG = {
    "epochs": 50,
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "patience": 6,
    "seed": 42,
    "n_splits": 5,
    "dense_end": 801,           # first 801 cols → dense modality
    "assay": "NR.AhR",
}

# ── Model-specific (only architecture params differ) ───────────────────
MODEL_CONFIGS = {
    "SingleMLP":               {"hidden_dims": [512, 256, 128]},
    "DualEncoderConcatMLP":    {"encoder_hidden": 256, "head_hidden": 128},
    "DualEncoderTransformer":  {"embed_dim": 256, "n_heads": 4, "n_layers": 2},
    "DualEncoderSplineKAN":    {"n_knots": 8},
    "DualEncoderFourierKAN":   {"fourier_terms": 6},
    "HybridKAN":               {"fourier_terms": 6, "wavelet_terms": 4},
    "SymbolicRegKAN":          {"fourier_terms": 6, "l1_lambda": 1e-3},
    "CrossAttentionKANGating": {"n_heads": 4, "fourier_terms": 6},
    "FullModel":               {"fourier_terms": 6, "wavelet_terms": 4,
                                "l1_lambda": 1e-3, "n_heads": 4},
}

# ── Surgical ablation sweeps ───────────────────────────────────────────
SURGICAL_CONFIGS = {
    "kf_sweep":       [2, 4, 6, 8, 12],       # Fourier terms
    "M_sweep":        [4, 8, 16],              # Wavelet terms
    "residual":       [True, False],           # residual in fusion
    "pos_weight":     [True, False],           # class-weight toggle
    "threshold":      ["fixed_0.5", "youden", "f1_optimal"],
    "fusion_timing":  ["early", "late"],       # KAN before vs after encoder
}

# ── Display names for paper tables ─────────────────────────────────────
MODEL_DISPLAY_NAMES = {
    "SingleMLP":               "Single MLP",
    "DualEncoderConcatMLP":    "Dual-Enc + Concat",
    "DualEncoderTransformer":  "Dual-Enc + Transformer",
    "DualEncoderSplineKAN":    "Dual-Enc + Spline-KAN",
    "DualEncoderFourierKAN":   "Dual-Enc + Fourier-KAN (ours)",
    "HybridKAN":               "Hybrid KAN (F+W)",
    "SymbolicRegKAN":          "Symbolic-Reg KAN",
    "CrossAttentionKANGating": "Cross-Attn KAN Gate",
    "FullModel":               "Full Model",
}
