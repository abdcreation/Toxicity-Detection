# Mathematical Foundations of Fourier-KAN

## 1. Kolmogorov-Arnold Representation Theorem

The theoretical basis for KAN is the **Kolmogorov-Arnold Representation Theorem** (1957):

> Any multivariate continuous function `f: [0,1]ⁿ → ℝ` can be represented as:
>
> `f(x₁, ..., xₙ) = Σ_{q=0}^{2n} Φ_q ( Σ_{p=1}^{n} φ_{q,p}(x_p) )`

where `Φ_q` and `φ_{q,p}` are continuous univariate functions.

**Implication for Neural Networks:** Instead of fixed activation functions at *nodes* (as in MLP), KAN places *learnable* activation functions on *edges*, enabling data-adaptive transformations.

---

## 2. Fourier-KAN Layer

### Forward Pass

Given input `x ∈ ℝ^{d_in}`, the Fourier-KAN layer computes:

```
φ(x_j) = a₀ⱼ + Σ_{k=1}^{K} [aₖⱼ · cos(k·x_j) + bₖⱼ · sin(k·x_j)] + W_res · x_j
```

where:
- `K` = number of Fourier frequencies (hyperparameter, default K=4)
- `aₖⱼ, bₖⱼ` = learnable cosine/sine coefficients
- `W_res · x_j` = residual linear connection (stabilizes training)

### Output Dimension

For a layer `FourierKAN(d_in → d_out)`:

```
y_i = Σ_j φᵢⱼ(x_j),    i = 1, ..., d_out
```

Total learnable parameters: `d_out × d_in × (2K + 1) + d_out × d_in`

For our fusion layer (512→512, K=4): **≈ 2.36M parameters**

---

## 3. Dual Encoder Architecture

### Dense Encoder

```
Input: x_dense ∈ ℝ^{801}   (molecular descriptors)

MinMaxScaler(per fold) → x_dense ∈ [0, 1]^{801}
Linear(801 → 256) → BatchNorm → GELU → Dropout(0.3) → ℝ^{256}
```

### Sparse Encoder

```
Input: x_sparse ∈ ℝ^{843}  (binary fingerprints, SMOTE may create negatives)

log1p(max(0, x_sparse)) → x_sparse ≥ 0, compressed
Linear(843 → 256) → BatchNorm → GELU → Dropout(0.3) → ℝ^{256}
```

### Fusion

```
z = Concat([h_dense, h_sparse]) ∈ ℝ^{512}
z̃ = FourierKAN(512 → 512)(z) + z     # residual
ŷ = MLP(z̃) ∈ (0, 1)                  # toxicity probability
```

---

## 4. Loss Function

### Binary Cross-Entropy with Class Weighting

```
L = -1/N Σᵢ [ w⁺ · yᵢ · log(σ(ŷᵢ)) + (1-yᵢ) · log(1-σ(ŷᵢ)) ]
```

where `w⁺ = n_neg / n_pos ≈ 8.0` penalizes false negatives.

**Justification:** Missing a toxic compound (false negative) is far more dangerous in drug safety than a false positive.

---

## 5. Evaluation Metrics

### Primary

| Metric | Formula | Why |
|--------|---------|-----|
| **AUC-ROC** | Area under ROC | Standard Tox21 metric |
| **PR-AUC** | Area under PR curve | More sensitive to class imbalance |

### Secondary

| Metric | Formula |
|--------|---------|
| F1-Score | `2·P·R / (P+R)` |
| Balanced Accuracy | `(Sensitivity + Specificity) / 2` |
| MCC | `(TP·TN − FP·FN) / √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]` |

### Calibration

| Metric | Interpretation |
|--------|---------------|
| ECE (Expected Calibration Error) | How well predicted probabilities match actual frequencies |
| Brier Score | Mean squared error of probability predictions |

---

## 6. Statistical Tests

To validate that improvements are not due to chance:

| Test | Use Case |
|------|----------|
| **Paired Wilcoxon** | Compare KAN vs MLP across 5 folds |
| **DeLong test** | Compare AUC values with confidence intervals |
| **Cohen's d** | Effect size for practical significance |
| **Cliff's delta** | Non-parametric effect size |

---

*Document: Mathematical Foundations of Fourier-KAN for Toxicity Prediction*  
*Last updated: 2026*
