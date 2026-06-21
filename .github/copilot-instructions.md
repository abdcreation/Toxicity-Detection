# Copilot Instructions for Tox21 MLP Toxicity Prediction

## Project Overview
This is a **chemical toxicity prediction system** using Multilayer Perceptron (MLP) on the **Tox21 NR-AhR assay dataset**. The pipeline implements rigorous ML practices including stratified k-fold cross-validation, prevention of data leakage, and dual feature preprocessing strategies.

**Key Dataset:** ~8,900 training compounds (SMOTE-balanced) + 610 test compounds

## Critical Architecture & Data Flow

### 1. **Data Pipeline: The "Dual Split" Strategy**
The codebase implements a sophisticated feature preprocessing approach that MUST be maintained:

- **Dense features** (columns 1-801): MinMaxScaler normalization (value range: 0-1)
- **Sparse features** (columns 802-1644): log1p transformation to handle fingerprints from SMOTE interpolation
- **Key files:** `SMOTE_balanced_data.csv` (training), `S_NR.AhR_te.csv` (test), `data/S_NR.AhR_tr.csv` (original)

When processing features, ALWAYS:
```python
X_dense = X[:, :801]          # Dense features
X_sparse = X[:, 801:]          # Sparse features
# Fit scaler ONLY on training data per fold (prevents leakage)
X_dense_scaled = scaler.fit_transform(X_train_dense)
X_sparse_log = np.log1p(X_train_sparse)
```

### 2. **Negative Value Handling Pattern**
SMOTE interpolation generates negative values in fingerprints (biologically invalid). The codebase handles this with:
```python
def replace_negatives(x):
    return max(0, x)
dataSet = dataSet.map(replace_negatives)  # Not iterative cleaning
```
Apply this to BOTH training and test data identically. Typically removes ~85,000 negative values from training set.

### 3. **Data Leakage Prevention Principle**
This project explicitly prevents leakage through:
- **Per-fold scaling:** MinMaxScaler fitted on training portion of each fold, then applied to validation portion
- **Test set segregation:** Test data preprocessing (negative removal, feature splitting) happens separately in dedicated cells BEFORE cross-validation
- **No test involvement during training:** Final model trains on full training set (no early stopping using test metrics)

When modifying cross-validation logic, verify that scaler is fit INSIDE the fold loop on `X_train_fold`, not globally.

## ML Pipeline Structure (Notebook Cells)

| Step | Focus | Key Output |
|------|-------|-----------|
| 1-3 | Load data, clean negatives, extract X/y | X:(8900×1644), y:(8900,) |
| 4-5 | Split dense/sparse; test data preprocessing | X_dense, X_sparse, X_test_dense, X_test_sparse |
| 6 | Define MLP: [1644]→[512]→[128]→[1] with BatchNorm+Dropout(0.3) | Model architecture |
| 7 | **5-fold Stratified CV** with Adam optimizer | Cross-validation metrics |
| 8 | Final model on full training; evaluate on held-out test | Test set performance |
| 9-10 | Visualization & CSV export | mlp_*results.csv files |

**Critical:** Steps 7-8 use different thresholds: CV uses 0.8, final test uses 0.5 (see optimization analysis).

## Model Architecture Details
```python
ToxicityMLP:
  fc1: Linear(1644, 512) → BatchNorm → ReLU → Dropout(0.3)
  fc2: Linear(512, 128) → BatchNorm → ReLU → Dropout(0.3)
  fc3: Linear(128, 1) → Sigmoid (via BCEWithLogitsLoss)
```
- **Imbalance handling:** Weighted BCEWithLogitsLoss with `pos_weight = n_negatives / n_positives`
- **Training:** 30 epochs, batch size 64, Adam(lr=0.001), early stopping (patience=3, no improvement)

## Common Workflows

### Running Cross-Validation
Execute cells sequentially 1→8. The CV loop (cell 7) runs 5 folds, applies per-fold scaling, computes precision/recall/AUC. Early stopping triggers if validation loss doesn't improve for 3 epochs.

### Adding a New Evaluation Metric
Add to `fold_metrics` dictionary (e.g., `fold_metrics['specificity']`) and update the confusion matrix calculation:
```python
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
fold_metrics['specificity'].append(specificity)
```

### Modifying the Model
Edit `ToxicityMLP` class (cell 6). Changes propagate to both CV training (cell 7) and final training (cell 8). Verify BatchNorm dimensions match layer outputs.

## Project-Specific Patterns

### Class Imbalance: Stratified K-Fold + Weighted Loss
- **Not** random split or simple 80/20 (violates stratification)
- **Use:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Why:** Ensures each fold has ~11% toxic samples (matches overall distribution)

### Threshold Optimization
The codebase explores threshold tuning (see `threshold_optimization_analysis.png`):
- CV predictions: threshold=0.8 (prioritizes specificity)
- Test predictions: threshold=0.5 (default, balances precision/recall)
- Document any threshold changes in CSV headers

### Feature Dimension Assumptions
- Total features: 1644 (last column is target y)
- Dense/sparse boundary at column 801 is hardcoded in multiple cells
- If retraining on different data, verify this split assumption

## Debugging Checklist

**"X_test not defined" errors:**
- Verify cell 5 (test data extraction) executed before cell 7 (CV)
- Check `X_test.shape == (610, 1644)` and `y_test.shape == (610,)`

**Poor CV metrics (accuracy <0.7):**
- Confirm negative values removed: `(X >= 0).all().all()` should be True
- Verify class distribution: Non-toxic >> Toxic (expected imbalance)
- Check early stopping isn't triggering too early (reduce patience if overfitting)

**Test set performance much worse than CV:**
- Likely cause: different preprocessing (e.g., global scaler fit on all data instead of per-fold)
- Ensure `scaler_fold.fit_transform(X_train_fold)` not `scaler_full.fit_transform(all_X)`

## File Outputs & Interpretation

| File | Contents | Notes |
|------|----------|-------|
| `mlp_cv_results.csv` | Mean/std metrics per fold | Primary evaluation |
| `mlp_predictions.csv` | y_true, y_pred, y_proba | Error analysis |
| `mlp_summary.csv` | Single-row overall statistics | Quick reference |
| `mlp_toxicity_cv_results.png` | 2×2 subplot: accuracy/F1/AUC box plots, confusion matrix, sensitivity/specificity | Visual summary |

## References in Codebase

- **CHANGES_MADE.md**: Documents evolution (e.g., test data extraction fixes)
- **data/S_NR.AhR_tr.csv**: Original unbalanced training set (reference only)
- **threshold_*analysis.png**: Justifies threshold selection; reference for parameter tuning

---

**Last Updated:** Oct 2025 | **Python:** 3.x | **Key Libraries:** torch, sklearn, pandas, numpy
