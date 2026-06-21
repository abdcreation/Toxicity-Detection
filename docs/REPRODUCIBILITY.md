# Reproducibility Guide

This document provides step-by-step instructions to exactly reproduce the results reported in this project.

## Hardware Used

- CPU: Any modern CPU (Intel/AMD)
- GPU: NVIDIA GPU with CUDA (optional; CPU training also works)
- RAM: ≥ 8 GB recommended

## Software Environment

```bash
Python 3.9.x
PyTorch 2.0.x
scikit-learn 1.3.x
numpy 1.24.x
pandas 2.0.x
```

## Random Seeds (Fixed)

All experiments use **seed = 42** throughout:

```python
import random, numpy as np, torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

## Step-by-Step Reproduction

### 1. Environment Setup

```bash
git clone https://github.com/abdcreation/Toxicity-Detection.git
cd Toxicity-Detection
pip install -r requirements.txt
```

### 2. Data Preparation

Download Tox21 NR-AhR data from the [NIH Tox21 Challenge](https://tripod.nih.gov/tox21/challenge/) and place:

```
data/S_NR.AhR_tr.csv   # Training set
data/S_NR.AhR_te.csv   # Test set
```

### 3. Run Main Experiment

```bash
jupyter notebook notebooks/toxicity_kan_sparse_cv.ipynb
# Run all cells (Kernel → Restart & Run All)
# Expected runtime: ~30 min on CPU
```

### 4. Run Baseline

```bash
jupyter notebook notebooks/toxicity_prediction_MLP.ipynb
# Run all cells
# Expected runtime: ~10 min on CPU
```

### 5. Run Benchmark Comparison

```bash
python scripts/comparisons/run_4way_comparison.py
# Outputs: tox21_4way_comparison_*.png and *.csv
```

### 6. Generate Charts

```bash
python generate_three_way_charts.py
# Outputs: three_way_bars.png, three_way_lines.png
```

## Expected Results

| Experiment | Expected AUC (NR-AhR) | Tolerance |
|-----------|----------------------|-----------|
| Fourier-KAN (ours) | 0.928 ± 0.015 | ±0.01 |
| MLP Baseline | 0.906 ± 0.012 | ±0.01 |
| Mean across 12 assays | 0.8529 ± 0.005 | ±0.005 |

> Note: Minor differences (< 1%) may occur due to floating-point precision differences across hardware.

## Checklist

- [x] Random seeds fixed (seed=42)
- [x] Per-fold preprocessing (no data leakage)
- [x] 5-fold stratified cross-validation
- [x] Class weighting (pos_weight = n_neg/n_pos)
- [x] All hyperparameters documented in `KAN_METHODOLOGY.md`
- [x] Evaluation metrics: AUC, F1, Balanced Accuracy, MCC
- [x] Statistical comparison: Wilcoxon, DeLong
