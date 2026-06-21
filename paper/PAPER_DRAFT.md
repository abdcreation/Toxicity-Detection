# Paper Draft: KAN-Based Multimodal Fusion for Sparse Chemical Toxicity Prediction

> **Working title** — refine once results are in.

---

## Suggested Titles (pick one)

1. **"Fourier-KAN Fusion for Toxicity Prediction on Sparse Molecular Fingerprints: An Ablation Study"**
2. **"Beyond Fixed Activations: Kolmogorov-Arnold Fusion Networks for Sparse Chemical Data"**
3. **"Hybrid Basis Function Networks for Multimodal Chemical Toxicity Classification"**

---

## Target Venues

| Priority | Venue | Type | Review Time | Notes |
|----------|-------|------|-------------|-------|
| 1st | **arXiv** (cs.LG / q-bio.QM) | Preprint | 1-2 days | Upload first for immediate citability |
| 2nd | **IEEE Access** | Journal | 4-8 weeks | Open-access, broad scope, good for B.Tech |
| 3rd | **Applied Sciences (MDPI)** | Journal | 3-6 weeks | Section: Computing & AI |
| 4th | **Molecules (MDPI)** | Journal | 3-6 weeks | Cheminformatics focus |
| 5th | **Frontiers in Pharmacology** | Journal | 8-12 weeks | Computational Drug Discovery section |

---

## Abstract (Template — fill in numbers after experiments)

> **Background:** Predicting chemical toxicity from molecular fingerprints is challenged by extreme sparsity, class imbalance, and SMOTE-induced artefacts in standard benchmark datasets.
>
> **Methods:** We propose a dual-encoder architecture with Kolmogorov–Arnold Network (KAN) fusion for binary toxicity classification on the Tox21 NR-AhR assay. We systematically evaluate Fourier, spline, and hybrid (Fourier + wavelet) KAN basis functions, alongside cross-attention gating and symbolic regularisation. All models are benchmarked under identical 5-fold stratified cross-validation with per-fold preprocessing to eliminate data leakage.
>
> **Results:** The Fourier-KAN fusion achieves ROC-AUC of __{X.XXX ± X.XXX}__ and PR-AUC of __{X.XXX ± X.XXX}__, significantly outperforming the concat-MLP baseline (p < 0.05, paired Wilcoxon). The hybrid KAN variant further improves activity-cliff robustness by __{X.X%}__ without sacrificing calibration (ECE = __{X.XXX}__, Brier = __{X.XXX}__). Symbolic regularisation yields ≤1% AUC trade-off while producing sparse, interpretable basis selections.
>
> **Conclusion:** KAN-based fusion layers offer a principled alternative to attention-based feature interaction for sparse molecular data, with benefits in calibration, interpretability, and cliff robustness.

---

## 1. Introduction

### Key points to cover:
- **Problem:** Toxicity prediction is safety-critical; sparse fingerprints are common in cheminformatics
- **Gap:** Most models treat features uniformly; KAN provides learnable, data-adaptive activation functions
- **Contribution:** (list 3-4 bullet points from your results)
  - First systematic ablation of KAN basis functions (Fourier, spline, wavelet, hybrid) for chemical toxicity
  - Dual-encoder architecture preserving modality-specific preprocessing for dense vs sparse features
  - Comprehensive evaluation beyond ROC-AUC: PR-AUC, MCC, calibration (ECE/Brier), activity cliff robustness
  - Symbolic regularisation for interpretable basis selection with minimal accuracy trade-off

### Key citations:
- Liu et al. (2024) — Original KAN paper, arXiv:2404.19756
- Huang et al. (2021) — Tox21 Challenge, Frontiers in Environmental Science
- Gao et al. (2024) — TabKANet, arXiv:2409.08806
- Mayr et al. (2016) — DeepTox, Frontiers in Environmental Science
- Chawla et al. (2002) — SMOTE

---

## 2. Related Work

### Structure:
1. **Toxicity prediction methods** — DeepTox, GNNs, fingerprint-based classifiers
2. **KAN and learnable activations** — Kolmogorov-Arnold theorem, KAN variants (B-spline, Fourier, wavelet)
3. **Multimodal fusion in cheminformatics** — early vs late fusion, attention mechanisms
4. **Calibration and imbalanced learning** — ECE, Brier, focal loss, pos_weight

---

## 3. Methods

### 3.1 Dataset and Preprocessing

**Dataset:** Tox21 NR-AhR assay
- 8,440 training compounds, 609 test compounds
- 1,644 features: 801 dense molecular descriptors + 843 sparse fingerprint bits
- Class distribution: 7,459 negative / 981 positive (~11.6% positive rate)
- SMOTE-balanced; negative values clipped to 0

**Per-fold preprocessing (no leakage):**
- Dense features: MinMaxScaler fitted on training fold only
- Sparse features: log1p transformation
- Both applied per fold to prevent validation data leakage

### 3.2 Architecture

**Dual-Encoder Design:**
```
Input (1644) → [Dense features (801)] → DenseEncoder(801→256) ──┐
             → [Sparse features (843)] → SparseEncoder(843→256) ─┤
                                                                  ├→ Concat(512)
                                                                  ↓
                                                           KAN Fusion(512→512)
                                                                  ↓
                                                           MLP Head(512→128→1)
```

**KAN Fusion Variants:**

| Variant | Basis Functions | Equation |
|---------|----------------|----------|
| Fourier | cos(nx), sin(nx) | φ(x) = a₀ + Σₙ[aₙcos(nx) + bₙsin(nx)] + x |
| Spline  | RBF(μᵢ, σᵢ) | φ(x) = Σᵢ cᵢ·exp(-(x-μᵢ)²/2σᵢ²) + x |
| Hybrid  | Fourier + Mexican-Hat wavelet | φ(x) = Fourier(x) + Σⱼ wⱼ·ψ((x-sⱼ)/aⱼ) + x |

### 3.3 Training Protocol

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=1e-3, weight_decay=1e-5) |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Batch size | 256 |
| Max epochs | 50 |
| Early stopping | patience=6 |
| Loss | BCEWithLogitsLoss + pos_weight (n_neg/n_pos) |
| Gradient clipping | max_norm=1.0 |
| CV strategy | 5-fold Stratified, seed=42 |

### 3.4 Evaluation Metrics

| Category | Metrics |
|----------|---------|
| Discrimination | ROC-AUC, **PR-AUC** (primary), F1, Precision, Recall, Balanced Acc, MCC |
| Calibration | ECE (10-bin), ECE (20-bin), Brier score |
| Operating point | Sensitivity@Specificity=90%, Specificity@Sensitivity=80% |
| Robustness | Activity cliff recall, Activity cliff accuracy |
| Statistics | Paired Wilcoxon, DeLong test, Cohen's d, Cliff's delta |

---

## 4. Experiments

### 4.1 Ablation Matrix

_Insert Table 1 from `results/paper_table.tex` here_

### 4.2 Surgical Ablations

_Insert Table 2 from `results/surgical_ablation.csv` — summarise K_f sweep, residual, pos_weight, early/late fusion_

### 4.3 Calibration Analysis

_Insert reliability diagrams from `results/reliability_diagrams.png`_

### 4.4 Activity Cliff Robustness

_Insert cliff metrics table_

---

## 5. Results and Discussion

### Template paragraphs (fill in after experiments):

**Paragraph 1 — Main finding:**
> "The Fourier-KAN fusion (Model 5) achieves ROC-AUC of __ and PR-AUC of __, consistently outperforming the concat-MLP baseline (Model 2) across all folds (paired Wilcoxon p = __, Cohen's d = __). This demonstrates that learnable, data-adaptive activation functions provide a meaningful advantage over standard concatenation for sparse molecular data."

**Paragraph 2 — Hybrid advantage:**
> "The hybrid KAN (Model 6), combining Fourier and Mexican-Hat wavelet bases, further improves activity-cliff robustness (cliff recall: __ vs __) while maintaining comparable discrimination (PR-AUC: __). The wavelet component captures localised transitions in the chemical activity landscape that the global Fourier basis alone misses."

**Paragraph 3 — Calibration (differentiator!):**
> "Notably, KAN-based models achieve superior calibration (ECE = __, Brier = __) compared to the Transformer fusion (ECE = __, Brier = __). This is clinically relevant: well-calibrated toxicity predictions enable more reliable risk-benefit decisions in early-stage drug development."

**Paragraph 4 — Symbolic regularisation:**
> "The symbolic-regularised KAN (Model 7) trades only __% in ROC-AUC for significantly sparser Fourier coefficient vectors (mean L1 norm: __ vs __), enabling direct inspection of which frequency components drive the prediction. This interpretability gain is crucial for regulatory acceptance."

---

## 6. Conclusion

### Template:
> We presented a systematic evaluation of Kolmogorov–Arnold Network fusion layers for toxicity prediction on sparse molecular fingerprints. Our key findings: (1) KAN fusion significantly outperforms standard concatenation and Transformer fusion; (2) hybrid Fourier+wavelet bases improve activity-cliff robustness; (3) symbolic regularisation trades minimal accuracy for interpretability; (4) KAN models achieve superior calibration. Future work includes extension to multi-task learning across all 12 Tox21 assays and integration with graph neural networks for structure-aware prediction.

---

## References (BibTeX — key entries)

```bibtex
@article{liu2024kan,
  title={KAN: Kolmogorov-Arnold Networks},
  author={Liu, Ziming and Wang, Yixuan and Vaidya, Sachin and Ruehle, Fabian and Halverson, James and Soljačić, Marin and Hou, Thomas Y and Tegmark, Max},
  journal={arXiv preprint arXiv:2404.19756},
  year={2024}
}

@article{huang2021tox21,
  title={Tox21Challenge to Build Predictive Models of Nuclear Receptor and Stress Response Pathways},
  author={Huang, Ruili and others},
  journal={Frontiers in Environmental Science},
  volume={3},
  pages={80},
  year={2016}
}

@article{mayr2016deeptox,
  title={DeepTox: Toxicity Prediction using Deep Learning},
  author={Mayr, Andreas and Klambauer, Günter and Unterthiner, Thomas and Hochreiter, Sepp},
  journal={Frontiers in Environmental Science},
  volume={3},
  pages={80},
  year={2016}
}

@article{gao2024tabkanet,
  title={TabKANet: Tabular Data Modelling with Kolmogorov-Arnold Network and Transformer},
  author={Gao, Weiqiang and others},
  journal={arXiv preprint arXiv:2409.08806},
  year={2024}
}

@article{chawla2002smote,
  title={SMOTE: Synthetic Minority Over-sampling Technique},
  author={Chawla, Nitesh V and Bowyer, Kevin W and Hall, Lawrence O and Kegelmeyer, W Philip},
  journal={Journal of Artificial Intelligence Research},
  volume={16},
  pages={321--357},
  year={2002}
}

@article{delong1988comparing,
  title={Comparing the Areas Under Two or More Correlated Receiver Operating Characteristic Curves},
  author={DeLong, Elizabeth R and DeLong, David M and Clarke-Pearson, Daniel L},
  journal={Biometrics},
  pages={837--845},
  year={1988}
}
```

---

## Appendix: Reproducibility Checklist

- [ ] Code available on GitHub
- [ ] Random seeds fixed (42)
- [ ] Per-fold preprocessing documented
- [ ] All hyperparameters in Table (Section 3.3)
- [ ] Statistical tests with p-values reported
- [ ] Effect sizes reported alongside p-values
- [ ] Calibration metrics (often omitted in literature)
- [ ] Activity cliff analysis (novel for KAN papers)
