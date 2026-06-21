"""
All 9 model variants for the ablation study.

Every model accepts input of shape ``(batch, 1644)`` and returns logits
of shape ``(batch, 1)``.  Models that use symbolic regularisation expose a
``get_regularization_loss()`` method (returns 0.0 for non-regularised models).

Registry
--------
>>> from ablation.models import MODEL_REGISTRY
>>> for name, cls in MODEL_REGISTRY.items():
...     model = cls()
...     print(name, sum(p.numel() for p in model.parameters()))
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


DENSE_END = 801  # first 801 features → dense modality


# ════════════════════════════════════════════════════════════════════════
#  Shared Encoders  (identical to notebook)
# ════════════════════════════════════════════════════════════════════════

class DenseEncoder(nn.Module):
    def __init__(self, in_dim=801, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Dropout(0.3),
        )

    def forward(self, x):
        return self.net(x)


class SparseEncoder(nn.Module):
    def __init__(self, in_dim=843, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Dropout(0.3),
        )

    def forward(self, x):
        return self.net(x)


# ════════════════════════════════════════════════════════════════════════
#  Fusion Layers
# ════════════════════════════════════════════════════════════════════════

class FourierKANFusion(nn.Module):
    """KAN fusion using a truncated Fourier series (from notebook).

    φ(x) = a₀ + Σₙ [aₙ cos(nx) + bₙ sin(nx)]  +  x   (residual)
    """

    def __init__(self, in_dim, out_dim=512, fourier_terms=6,
                 use_residual=True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.fourier_terms = fourier_terms
        self.use_residual = use_residual

        self.a0 = nn.Parameter(torch.zeros(out_dim))
        self.an = nn.Parameter(torch.randn(fourier_terms, out_dim) * 0.02)
        self.bn = nn.Parameter(torch.randn(fourier_terms, out_dim) * 0.02)

        self.post = nn.Sequential(nn.BatchNorm1d(out_dim), nn.Dropout(0.4))

    def forward(self, x):
        base = self.linear(x)
        fused = self.a0.unsqueeze(0).expand(base.size(0), -1)
        for n in range(1, self.fourier_terms + 1):
            fused = fused + (self.an[n - 1] * torch.cos(n * base)
                             + self.bn[n - 1] * torch.sin(n * base))
        if self.use_residual:
            fused = fused + base
        return self.post(fused)


class SplineKANFusion(nn.Module):
    """KAN fusion using learnable RBF-spline basis functions.

    Each basis ψ_i(x) = c_i · exp(- (x - μ_i)² / (2 σ_i²) )
    with learnable centres μ, widths σ, and coefficients c.
    """

    def __init__(self, in_dim, out_dim=512, n_knots=8):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.n_knots = n_knots

        self.knots  = nn.Parameter(
            torch.linspace(-2, 2, n_knots).unsqueeze(1).expand(-1, out_dim).clone())
        self.coeffs = nn.Parameter(torch.randn(n_knots, out_dim) * 0.02)
        self.widths = nn.Parameter(torch.ones(n_knots, out_dim) * 0.5)

        self.post = nn.Sequential(nn.BatchNorm1d(out_dim), nn.Dropout(0.4))

    def forward(self, x):
        base = self.linear(x)
        spline = torch.zeros_like(base)
        for i in range(self.n_knots):
            dist_sq = (base - self.knots[i]) ** 2
            rbf = torch.exp(-dist_sq / (2 * self.widths[i].abs().clamp(min=0.01)))
            spline = spline + self.coeffs[i] * rbf
        return self.post(spline + base)          # residual


class HybridKANFusion(nn.Module):
    """KAN fusion combining Fourier series **and** Mexican-Hat wavelet bases.

    Fourier captures global periodic structure; wavelets capture localised
    transitions — complementary for chemical activity landscapes.
    """

    def __init__(self, in_dim, out_dim=512, fourier_terms=6,
                 wavelet_terms=4):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.fourier_terms = fourier_terms
        self.wavelet_terms = wavelet_terms

        # Fourier
        self.a0 = nn.Parameter(torch.zeros(out_dim))
        self.an = nn.Parameter(torch.randn(fourier_terms, out_dim) * 0.02)
        self.bn = nn.Parameter(torch.randn(fourier_terms, out_dim) * 0.02)

        # Wavelet (Mexican Hat / Ricker)
        self.w_scales = nn.Parameter(
            torch.linspace(0.5, 2.0, wavelet_terms)
                 .unsqueeze(1).expand(-1, out_dim).clone())
        self.w_shifts = nn.Parameter(
            torch.linspace(-1.0, 1.0, wavelet_terms)
                 .unsqueeze(1).expand(-1, out_dim).clone())
        self.w_coeffs = nn.Parameter(
            torch.randn(wavelet_terms, out_dim) * 0.02)

        self.post = nn.Sequential(nn.BatchNorm1d(out_dim), nn.Dropout(0.4))

    def forward(self, x):
        base = self.linear(x)

        # Fourier component
        fourier = self.a0.unsqueeze(0).expand(base.size(0), -1)
        for n in range(1, self.fourier_terms + 1):
            fourier = fourier + (self.an[n - 1] * torch.cos(n * base)
                                 + self.bn[n - 1] * torch.sin(n * base))

        # Wavelet component (Mexican Hat)
        wavelet = torch.zeros_like(base)
        for i in range(self.wavelet_terms):
            s = self.w_scales[i].abs().clamp(min=0.01)
            t = (base - self.w_shifts[i]) / s
            psi = (1 - t ** 2) * torch.exp(-0.5 * t ** 2)
            wavelet = wavelet + self.w_coeffs[i] * psi

        return self.post(fourier + wavelet + base)   # residual


# ════════════════════════════════════════════════════════════════════════
#  Model 1 — Single MLP (no modality split)
# ════════════════════════════════════════════════════════════════════════

class SingleMLP(nn.Module):
    """Flat MLP baseline — no modality split, no KAN."""

    def __init__(self, in_dim=1644, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(),
                       nn.BatchNorm1d(h), nn.Dropout(0.3)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ════════════════════════════════════════════════════════════════════════
#  Model 2 — Dual-Encoder + Concat + MLP (remove KAN)
# ════════════════════════════════════════════════════════════════════════

class DualEncoderConcatMLP(nn.Module):
    """Dual encoders → concatenation → MLP head.  No KAN at all."""

    def __init__(self, dense_dim=801, sparse_dim=843,
                 encoder_hidden=256, head_hidden=128):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, encoder_hidden)
        self.sparse_encoder = SparseEncoder(sparse_dim, encoder_hidden)
        cat = encoder_hidden * 2
        self.head = nn.Sequential(
            nn.Linear(cat, head_hidden * 2), nn.ReLU(),
            nn.BatchNorm1d(head_hidden * 2), nn.Dropout(0.3),
            nn.Linear(head_hidden * 2, head_hidden), nn.ReLU(),
            nn.BatchNorm1d(head_hidden), nn.Dropout(0.3),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])
        s = self.sparse_encoder(x[:, DENSE_END:])
        return self.head(torch.cat([d, s], dim=1))


# ════════════════════════════════════════════════════════════════════════
#  Model 3 — Dual-Encoder + Transformer Fusion
# ════════════════════════════════════════════════════════════════════════

class DualEncoderTransformer(nn.Module):
    """Self-attention fusion over the two modality tokens."""

    def __init__(self, dense_dim=801, sparse_dim=843,
                 embed_dim=256, n_heads=4, n_layers=2):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, embed_dim)
        self.sparse_encoder = SparseEncoder(sparse_dim, embed_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads,
            dim_feedforward=embed_dim * 2, dropout=0.3,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer,
                                                 num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 2, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])
        s = self.sparse_encoder(x[:, DENSE_END:])
        seq = torch.stack([d, s], dim=1)           # (B, 2, embed)
        out = self.transformer(seq)                # (B, 2, embed)
        pooled = out.reshape(out.size(0), -1)      # (B, 2·embed)
        return self.head(pooled)


# ════════════════════════════════════════════════════════════════════════
#  Model 4 — Dual-Encoder + Spline-KAN Fusion
# ════════════════════════════════════════════════════════════════════════

class DualEncoderSplineKAN(nn.Module):
    def __init__(self, dense_dim=801, sparse_dim=843,
                 fusion_dim=512, n_knots=8):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, 256)
        self.sparse_encoder = SparseEncoder(sparse_dim, 256)
        self.fusion = SplineKANFusion(512, fusion_dim, n_knots)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])
        s = self.sparse_encoder(x[:, DENSE_END:])
        f = self.fusion(torch.cat([d, s], dim=1))
        return self.head(f)


# ════════════════════════════════════════════════════════════════════════
#  Model 5 — Dual-Encoder + Fourier-KAN  ★ current model ★
# ════════════════════════════════════════════════════════════════════════

class DualEncoderFourierKAN(nn.Module):
    """Exact replica of DeepADR_KAN from the notebook."""

    def __init__(self, dense_dim=801, sparse_dim=843,
                 fusion_dim=512, fourier_terms=6,
                 use_residual=True):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, 256)
        self.sparse_encoder = SparseEncoder(sparse_dim, 256)
        self.fusion = FourierKANFusion(512, fusion_dim, fourier_terms,
                                       use_residual=use_residual)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])
        s = self.sparse_encoder(x[:, DENSE_END:])
        f = self.fusion(torch.cat([d, s], dim=1))
        return self.head(f)


# ════════════════════════════════════════════════════════════════════════
#  Model 6 — Hybrid KAN (Fourier + Wavelet)
# ════════════════════════════════════════════════════════════════════════

class DualEncoderHybridKAN(nn.Module):
    def __init__(self, dense_dim=801, sparse_dim=843,
                 fusion_dim=512, fourier_terms=6, wavelet_terms=4):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, 256)
        self.sparse_encoder = SparseEncoder(sparse_dim, 256)
        self.fusion = HybridKANFusion(512, fusion_dim,
                                      fourier_terms, wavelet_terms)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])
        s = self.sparse_encoder(x[:, DENSE_END:])
        f = self.fusion(torch.cat([d, s], dim=1))
        return self.head(f)


# ════════════════════════════════════════════════════════════════════════
#  Model 7 — Symbolic-Regularised KAN  (Fourier + L1 sparsity)
# ════════════════════════════════════════════════════════════════════════

class DualEncoderSymbolicKAN(nn.Module):
    """Same architecture as FourierKAN but with L1 penalty on coefficients
    to encourage sparse, interpretable basis selections."""

    def __init__(self, dense_dim=801, sparse_dim=843,
                 fusion_dim=512, fourier_terms=6, l1_lambda=1e-3):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, 256)
        self.sparse_encoder = SparseEncoder(sparse_dim, 256)
        self.fusion = FourierKANFusion(512, fusion_dim, fourier_terms)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
        self.l1_lambda = l1_lambda

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])
        s = self.sparse_encoder(x[:, DENSE_END:])
        f = self.fusion(torch.cat([d, s], dim=1))
        return self.head(f)

    def get_regularization_loss(self):
        return self.l1_lambda * (self.fusion.an.abs().sum()
                                 + self.fusion.bn.abs().sum())


# ════════════════════════════════════════════════════════════════════════
#  Model 8 — Cross-Attention KAN Gating
# ════════════════════════════════════════════════════════════════════════

class CrossAttentionKANGating(nn.Module):
    """Cross-attention between modalities → KAN-gated fusion.

    Dense attends to Sparse (and vice versa) via multi-head cross-attention,
    followed by a Fourier-KAN layer whose output is multiplicatively gated.
    """

    def __init__(self, dense_dim=801, sparse_dim=843,
                 embed_dim=256, n_heads=4, fourier_terms=6):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, embed_dim)
        self.sparse_encoder = SparseEncoder(sparse_dim, embed_dim)

        self.cross_d2s = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=0.1, batch_first=True)
        self.cross_s2d = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=0.1, batch_first=True)
        self.ln_d = nn.LayerNorm(embed_dim)
        self.ln_s = nn.LayerNorm(embed_dim)

        cat = embed_dim * 2
        self.fusion = FourierKANFusion(cat, cat, fourier_terms)
        self.gate   = nn.Sequential(nn.Linear(cat, cat), nn.Sigmoid())

        self.head = nn.Sequential(
            nn.Linear(cat, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])       # (B, E)
        s = self.sparse_encoder(x[:, DENSE_END:])       # (B, E)

        dq = d.unsqueeze(1)                             # (B, 1, E)
        sq = s.unsqueeze(1)

        d_att, _ = self.cross_d2s(dq, sq, sq)           # dense ← sparse
        s_att, _ = self.cross_s2d(sq, dq, dq)           # sparse ← dense

        d_f = self.ln_d(d + d_att.squeeze(1))
        s_f = self.ln_s(s + s_att.squeeze(1))

        z = torch.cat([d_f, s_f], dim=1)
        kan = self.fusion(z)
        g   = self.gate(z)
        return self.head(kan * g)


# ════════════════════════════════════════════════════════════════════════
#  Model 9 — Full Model  (Cross-Attn + Hybrid KAN + L1)
# ════════════════════════════════════════════════════════════════════════

class FullModel(nn.Module):
    """All novelty components combined.

    Cross-attention gating  +  Hybrid KAN (Fourier + Wavelet)  +  L1
    symbolic regularisation.
    """

    def __init__(self, dense_dim=801, sparse_dim=843,
                 embed_dim=256, n_heads=4,
                 fourier_terms=6, wavelet_terms=4,
                 l1_lambda=1e-3):
        super().__init__()
        self.dense_encoder  = DenseEncoder(dense_dim, embed_dim)
        self.sparse_encoder = SparseEncoder(sparse_dim, embed_dim)

        self.cross_d2s = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=0.1, batch_first=True)
        self.cross_s2d = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=0.1, batch_first=True)
        self.ln_d = nn.LayerNorm(embed_dim)
        self.ln_s = nn.LayerNorm(embed_dim)

        cat = embed_dim * 2
        self.fusion = HybridKANFusion(cat, cat, fourier_terms, wavelet_terms)
        self.gate   = nn.Sequential(nn.Linear(cat, cat), nn.Sigmoid())

        self.head = nn.Sequential(
            nn.Linear(cat, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
        self.l1_lambda = l1_lambda

    def forward(self, x):
        d = self.dense_encoder(x[:, :DENSE_END])
        s = self.sparse_encoder(x[:, DENSE_END:])

        dq = d.unsqueeze(1)
        sq = s.unsqueeze(1)

        d_att, _ = self.cross_d2s(dq, sq, sq)
        s_att, _ = self.cross_s2d(sq, dq, dq)

        d_f = self.ln_d(d + d_att.squeeze(1))
        s_f = self.ln_s(s + s_att.squeeze(1))

        z   = torch.cat([d_f, s_f], dim=1)
        kan = self.fusion(z)
        g   = self.gate(z)
        return self.head(kan * g)

    def get_regularization_loss(self):
        return self.l1_lambda * (
            self.fusion.an.abs().sum()
            + self.fusion.bn.abs().sum()
            + self.fusion.w_coeffs.abs().sum()
        )


# ════════════════════════════════════════════════════════════════════════
#  Early-Fusion variant  (for surgical ablation)
# ════════════════════════════════════════════════════════════════════════

class EarlyFusionFourierKAN(nn.Module):
    """KAN applied to raw features *before* any encoder compression."""

    def __init__(self, in_dim=1644, fusion_dim=512, fourier_terms=6):
        super().__init__()
        self.fusion = FourierKANFusion(in_dim, fusion_dim, fourier_terms)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256), nn.ReLU(),
            nn.BatchNorm1d(256), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.head(self.fusion(x))


# ════════════════════════════════════════════════════════════════════════
#  Registry
# ════════════════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    "SingleMLP":               SingleMLP,
    "DualEncoderConcatMLP":    DualEncoderConcatMLP,
    "DualEncoderTransformer":  DualEncoderTransformer,
    "DualEncoderSplineKAN":    DualEncoderSplineKAN,
    "DualEncoderFourierKAN":   DualEncoderFourierKAN,
    "HybridKAN":               DualEncoderHybridKAN,
    "SymbolicRegKAN":          DualEncoderSymbolicKAN,
    "CrossAttentionKANGating": CrossAttentionKANGating,
    "FullModel":               FullModel,
}

# Surgical-only (not in main ablation by default)
SURGICAL_MODELS = {
    "EarlyFusionFourierKAN": EarlyFusionFourierKAN,
}
