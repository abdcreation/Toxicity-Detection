# Methodology & References — Sparse Modality KAN Project

**Authors:** [Your name]
**Date:** December 18, 2025

---

## Abstract
This report summarizes the methodology used to evaluate the Sparse Modality KAN model on the 12 Tox21 assays, and compares its performance to an MLP baseline and published benchmarks (e.g., DeepTox, AMAZIZ). The document includes data sources, preprocessing steps (dense/sparse split, negative sanitization, transforms), model architecture (DenseEncoder, SparseEncoder, FourierKAN fusion), training/CV protocols, evaluation metrics, reproduction steps, and references.

---

## 1. Introduction
The aim of this project is to design and evaluate a sparse‑aware neural architecture (Sparse Modality KAN) for predicting toxicity from molecular features, with a focus on handling sparse fingerprint modalities that are distorted by SMOTE-based balancing. Evaluation is performed per-assay (12 Tox21 assays) using stratified 5‑fold cross validation with ROC‑AUC as the primary metric.

---

## 2. Data
- Primary data: Tox21 assay files (train/test) in `data/` (e.g., `S_NR.AhR_tr.csv`, `S_NR.AhR_te.csv`).
- Aggregated comparison tables: `tox21_4way_comparison_data.csv`, `mlp_vs_kan_book1_merged.csv`.
- Key properties:
  - 12 assays (NR.* and SR.* families)
  - Strong class imbalance (non-toxic >> toxic)
  - Features: combination of dense descriptors and sparse fingerprints (fingerprints are high-dimensional and mostly binary).

---

## 3. Preprocessing
- Column split: **Dense features** = columns 0..800 (inclusive), **Sparse features** = columns 801..end. This split is defined explicitly in the notebook with `DENSE_END = 801`.
- Negative sanitization: SMOTE interpolation can produce negative values in fingerprint features. We replace negatives with 0 before any further transform:

  ```python
  X_raw = np.maximum(X_raw, 0)
  X_test_raw = np.maximum(X_test_raw, 0)
  ```

- Sparse transform: `log1p` is applied to sparse fingerprints after clipping to stabilize distribution and reduce the effect of outliers.
- Dense transform: `MinMaxScaler` is used on dense features with a **per-fold fit** (fitted on training split only inside each CV fold to prevent leakage).
- Class balancing and weighting: SMOTE used for balancing elsewhere in the pipeline; the model uses BCEWithLogitsLoss with `pos_weight = n_neg/n_pos` computed inside each fold.

---

## 4. Model Architecture
- **DenseEncoder:** Linear(in_dim=801 → 256) → ReLU → BatchNorm → Dropout(0.3)
- **SparseEncoder:** Linear(sparse_dim → 256) → ReLU → BatchNorm → Dropout(0.3)
- **FourierKANFusion:** Linear(512 → 512) + learnable Fourier coefficients (truncated to a few terms) + residual connection → BatchNorm → Dropout(0.4)
- **Head:** Linear(512 → 128) → ReLU → BatchNorm → Dropout → Linear(128 → 1) (logit)

Rationale: separate encoders extract modality-specific embeddings which are then fused by a Fourier-like KAN layer capable of learning nonlinear superpositions across modalities.

---

## 5. Training & Hyperparameters
- Optimizer: Adam (lr=1e-3)
- Batch size: 64–256 (noted in notebooks; use 64 for smaller-memory runs)
- Epochs: up to 30–50 with Early Stopping (patience 3–6) monitored on validation loss
- LR scheduler: ReduceLROnPlateau (factor=0.5, patience=3)
- Gradient clipping: clip_grad_norm_(1.0)
- Imbalance: BCEWithLogitsLoss with `pos_weight` computed from training set per fold

---

## 6. Cross-validation & Leakage Controls
- StratifiedKFold(n_splits=5, shuffle=True, random_state=42).
- Per-fold procedure (for each fold):
  1. Split raw arrays into train/val indices.
  2. Fit MinMaxScaler on `X_dense_train` only; transform validation and test accordingly.
  3. Transform sparse inputs via `log1p`, after replacing negatives with zero.
  4. Initialize a fresh model, compute fold `pos_weight`, and train with Early Stopping.
  5. Collect per-fold metrics and per-sample predictions for aggregation.
- Automated checks are in the notebook (recommended to keep them) to assert that sanitization and modality splits occurred correctly.

---

## 7. Evaluation & Reporting
- Primary metric: ROC-AUC per assay (mean ± std across folds). Secondary: accuracy, precision, recall, F1, specificity.
- Statistical testing: compare paired per-fold results using paired tests (Wilcoxon or paired t-test) to assess significance of AUC differences.
- Output artifacts: CSVs and images saved in `` (e.g., `mlp_vs_kan_book1_merged.csv`, `mlp_vs_kan_book1_bars.png`, `three_way_bars.png`).

**Example result (from current run):** Mean AUC (MLP): **85.33%** | Mean AUC (KAN): **85.83%** | Δ: **+0.50%** (see `mlp_vs_kan_book1_merged.csv`).

---

## 8. Reproducibility & Commands
- Environment:
  - Create venv and install dependencies:

  ```powershell
  python -m venv .venv
  & .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

- Reproduce key plots and tables:
  - Three-way charts (KAN vs DeepTox vs AMAZIZ): `python generate_three_way_charts.py`
  - MLP vs KAN charts & merged table: `cd ; python run_mlp_vs_kan_from_csv.py`
  - Create styled comparison XLSX: `python make_styled_xlsx.py`

- Keep seeds fixed in notebooks: `SEED = 42` is used and applied to numpy/torch RNGs.
- Save per-run metadata: commit hash, `requirements.txt`, seeds, and any `config.json` per run (recommended practice).

---

## 9. Limitations & Next Steps
- SMOTE can introduce unrealistic fingerprints; although clipping to zero is conservative, additional checks such as scaffold-split and evaluation on external datasets are recommended.
- Add probability calibration (Platt or isotonic) if thresholds are used operationally.
- Run scaffold-based or series-based splits to test generalization beyond stratified CV.
- Add SHAP/attribution analyses for explainability on top assays.

---

## 10. Mathematical Formulation
This section summarizes the formal notation and equations used in the pipeline and model so they can be reproduced and cited in formal write-ups.

### 10.1 Notation
- n: number of samples
- d: total number of features per sample
- d_D = 801: number of dense features (indices 0..800)
- d_S = d - d_D: number of sparse fingerprint features (indices 801..end)
- X \in \mathbb{R}^{n\times d}: full feature matrix. We write X = [X^{(D)}\;|\;X^{(S)}], where X^{(D)}\in\mathbb{R}^{n\times d_D} and X^{(S)}\in\mathbb{R}^{n\times d_S}
- y \in \{0,1\}^n: binary labels (0 = non-toxic, 1 = toxic)

### 10.2 Preprocessing
- Negative clipping (elementwise):

  \[ X \leftarrow \max(X, 0) \]

- Sparse fingerprint transform (elementwise log1p):

  \[ X^{(S)} \leftarrow \log(1 + X^{(S)}) \]

- Dense feature scaling (MinMax per-fold): for a training fold with per-feature min m_j and max M_j,

  \[ \tilde{x}_{ij}^{(D)} = \frac{x_{ij}^{(D)} - m_j}{M_j - m_j + \varepsilon} \]

  where \varepsilon is a small constant for numerical stability.

### 10.3 Encoders and Fusion
- Dense encoder (parametrized by W_D, b_D and activation φ):

  \[ h^{(D)} = \phi\big(W_D x^{(D)} + b_D\big),\quad h^{(D)} \in \mathbb{R}^{256} \]

- Sparse encoder (parametrized by W_S, b_S):

  \[ h^{(S)} = \phi\big(W_S x^{(S)} + b_S\big),\quad h^{(S)} \in \mathbb{R}^{256} \]

- Concatenate: z = [h^{(D)} ; h^{(S)}] \in \mathbb{R}^{512}

- Fourier KAN fusion: compute a linear base vector

  \[ b = W_f z + b_f, \quad b \in \mathbb{R}^{d_f} (d_f=512) \]

  and apply a truncated Fourier superposition per dimension i:

  \[
  F_i(z) = a_{0,i} + \sum_{n=1}^{N} \big( a_{n,i} \cos(n b_i) + b_{n,i} \sin(n b_i) \big) + b_i
  \]

  where \{a_{n,i}, b_{n,i}\} are learnable coefficients and N is the number of Fourier terms (small, e.g., 6).

  The fused vector is f = F(z) \in \mathbb{R}^{d_f}, followed by BatchNorm and Dropout.

### 10.4 Classification Head and Loss
- Final logits:

  \[ \ell = w^\top f + c, \quad \ell \in \mathbb{R}^n \]

- Probability via sigmoid: p = σ(\ell) = 1 / (1 + e^{-\ell})

- Weighted Binary Cross-Entropy (BCE) with pos_weight to handle class imbalance:

  Let n_+ and n_- be the number of positive and negative examples in the training fold. Define

  \[ \text{pos\_weight} = \frac{n_-}{\max(n_+,1)}. \]

  The per-sample weighted BCE loss is:

  \[ L = -\frac{1}{n} \sum_{i=1}^n \big(\text{pos\_weight} \cdot y_i \log p_i + (1-y_i) \log(1-p_i)\big). \]

  (In practice we use the numerically-stable BCEWithLogitsLoss which takes logits directly.)

### 10.5 Metrics
- True Positive Rate (sensitivity):

  \[ \text{TPR} = \frac{TP}{TP + FN} \]

- False Positive Rate:

  \[ \text{FPR} = \frac{FP}{FP + TN} \]

- ROC-AUC: area under the ROC curve, computed numerically (e.g., trapezoidal rule on sorted thresholds):

  \[ \text{AUC} = \int_0^1 \text{TPR}(t) \, d\text{FPR}(t) \]

- Report per-assay AUC as mean \(\pm\) standard deviation across CV folds.

### 10.6 Statistical Testing
- For paired per-fold comparisons of AUC between two methods (e.g., KAN vs MLP), we perform a Wilcoxon signed-rank test on paired AUCs \(\{AUC_k^{(1)}, AUC_k^{(2)}\}_{k=1}^K\) across K folds and report p-values and effect sizes.

### 10.7 Gradients and Backprop for the Fourier KAN Fusion Layer
This section derives the forward mapping used in the Fourier KAN fusion layer and the gradients required for backpropagation. It can be included as an appendix in formal write-ups.

Notation recap:
- Let \(z\in\mathbb{R}^{d_z}\) be the concatenated encoder output (here \(d_z=512\)).
- Let \(b = W_f z + b_f\in\mathbb{R}^{d_f}\) be the linear base projection (\(d_f=512\) in our implementation).
- For each output dimension \(i\in\{1,\dots,d_f\}\), define the fused scalar

  \[
  F_i(z) = a_{0,i} + \sum_{n=1}^N \big( a_{n,i}\cos(n b_i) + c_{n,i}\sin(n b_i)\big) + b_i,
  \]

  where \(N\) is the number of Fourier terms, and \(\{a_{n,i}, c_{n,i}\}\) and \(a_{0,i}\) are learnable coefficients.

Vector form: \(f = F(z)\in\mathbb{R}^{d_f}\) where \(F(\cdot)\) is applied elementwise.

Forward pass summary:
1. Compute linear projection: \(b = W_f z + b_f\). 
2. Compute base term: \(b\) and Fourier expansions per dimension.
3. Apply residual: \(f = b + \tilde{F}(b)\) (where \(\tilde{F}\) is the Fourier sum plus \(a_0\)).
4. Apply BatchNorm and Dropout before sending to the head.

Backward pass (gradients):
- Let the scalar loss be \(\mathcal{L}\). We require gradients \(\partial\mathcal{L}/\partial W_f\), \(\partial\mathcal{L}/\partial a_{n,i}}\), \(\partial\mathcal{L}/\partial c_{n,i}}\), \(\partial\mathcal{L}/\partial a_{0,i}}\), and \(\partial\mathcal{L}/\partial z\).

1) Gradient of \(F_i\) with respect to \(b_i\):

  \[
  \frac{\partial F_i}{\partial b_i} = 1 + \sum_{n=1}^N \big( -n a_{n,i} \sin(n b_i) + n c_{n,i} \cos(n b_i) \big).
  \]

  Define the vector \(J(b)\in\mathbb{R}^{d_f}\) with components \(J_i(b)=\partial F_i/\partial b_i\).

2) Gradient w.r.t. Fourier coefficients (scalar form):

  \[
  \frac{\partial \mathcal{L}}{\partial a_{0,i}} = \frac{\partial\mathcal{L}}{\partial f_i} \cdot 1,\qquad
  \frac{\partial \mathcal{L}}{\partial a_{n,i}} = \frac{\partial\mathcal{L}}{\partial f_i} \cdot \cos(n b_i),\qquad
  \frac{\partial \mathcal{L}}{\partial c_{n,i}} = \frac{\partial\mathcal{L}}{\partial f_i} \cdot \sin(n b_i).
  \]

  Vectorized: if \(g = \nabla_f \mathcal{L} \in \mathbb{R}^{d_f}\), then the gradients for the matrix of \(a_n\) coefficients are given by

  \[
  \frac{\partial\mathcal{L}}{\partial a_n} = g \odot \cos(n b),\qquad
  \frac{\partial\mathcal{L}}{\partial c_n} = g \odot \sin(n b),
  \]

  where \(\odot\) denotes elementwise product and cosine/sine applied elementwise.

3) Gradient w.r.t. the linear projection parameters:

  \[
  \frac{\partial\mathcal{L}}{\partial W_f} = \left( J(b) \odot g \right) z^T,\qquad
  \frac{\partial\mathcal{L}}{\partial b_f} = J(b) \odot g.
  \]

  Explanation: by chain rule, \(\partial\mathcal{L}/\partial W_f = (\partial\mathcal{L}/\partial f) (\partial f/\partial b)(\partial b/\partial W_f)\) and \(\partial b/\partial W_f\) is outer product with \(z\).

4) Gradient w.r.t. encoder outputs (to flow gradients back into Dense/Sparse encoders):

  \[
  \frac{\partial\mathcal{L}}{\partial z} = W_f^T ( J(b) \odot g ).
  \]

Notes on numerical stability and implementation:
- Initialize Fourier coefficients \(a_{n,i}, c_{n,i}\) small (e.g., \(\mathcal{N}(0, 0.02)\)) to avoid large oscillations early in training.
- Keep a small \(\varepsilon\) in any normalization to prevent division by zero in MinMax scaling.
- Use gradient clipping and weight decay to regularize training (already present in training utilities).

Complexity:
- Forward cost: one linear projection \(O(d_f d_z)\) plus O(N d_f) elementwise sin/cos operations.
- Backward cost: similar order; computing J(b) requires the same O(N d_f) work.

Recommended implementation detail:
- Compute sin/cos once per forward pass and cache them for backprop to avoid recomputation.
- Vectorize across the batch dimension and fuse elementwise operations for GPU efficiency.

---

## References
(Selected, formatted for inclusion in a report)

1. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research. — Explains SMOTE and motivation for handling interpolated fingerprints.

2. Rogers, D., & Hahn, M. (2010). *Extended-Connectivity Fingerprints (ECFP)*. Journal of Chemical Information and Modeling. — Canonical description of molecular fingerprints.

3. Mayr, A., Klambauer, G., Unterthiner, T., Steijaert, M., et al. (2016). *DeepTox: Toxicity prediction using deep learning*. Journal of Chemical Information and Modeling. — Baseline deep-learning approach for toxicity prediction.

4. Rahimi, A., & Recht, B. (2007). *Random Features for Large-Scale Kernel Machines*. NIPS. — Background on random / Fourier features.

5. Tancik, M., Srinivasan, P., Mildenhall, B., et al. (2020). *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*. arXiv:2006.10739. — Motivates Fourier-based feature expansions used in fusion layer design.

6. Kolmogorov, A. N. (1957). *On the representation of continuous functions of many variables by superpositions...* (Kolmogorov–Arnold theorem). — Theoretical foundation for KAN-like superposition approaches.

7. Fawcett, T. (2006). *An introduction to ROC analysis*. Pattern Recognition Letters. — ROC-AUC interpretation and reporting.

8. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NIPS. — Recommended method for model explainability.

9. Wilcoxon, F. (1945). *Individual comparisons by ranking methods*. — Use for paired testing between model results across CV folds.

10. RDKit: *Open-source cheminformatics toolkit*. https://www.rdkit.org/ — Tool for computing fingerprints and handling chemical structures.

---

## Appendix — Files & Scripts (quick reference)
- `notebooks/toxicity_kan_sparse_cv.ipynb` — Full model and CV notebook
- `run_mlp_vs_kan_from_csv.py` — Regression / comparsion script (MLP vs KAN across assays)
- `generate_three_way_charts.py` — Script generating the 3-way KAN/DeepTox/AMAZIZ plots
- `make_styled_xlsx.py` — Creates `tox21_comparison_styled.xlsx` with row renames and colors

---

If you want this converted to PDF or a slide-ready Methods handout (PowerPoint-ready bullets), I can generate and export it. Also happy to produce a BibTeX file for the references if you need one.
