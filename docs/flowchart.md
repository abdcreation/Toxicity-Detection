# Flowchart for `toxicity_kan_sparse_cv.ipynb`

This document explains the project flow and how to render the flowchart found in `docs/flowchart.dot`.

## How to render (Graphviz)

If you have Graphviz installed locally, rendering to PNG or SVG is straightforward:

```powershell
# Render PNG (Windows PowerShell)
dot -Tpng docs/flowchart.dot -o docs/flowchart.png
# Render SVG
dot -Tsvg docs/flowchart.dot -o docs/flowchart.svg
```

Use the `Graphviz` package or online renderers to preview the `.dot` source.

### Fallback & quick render script

If the `dot` binary isn't installed you can either install Graphviz or use the small fallback script that creates a simple textual PNG representation of the flowchart. Two helpful options in the repo:

- `scripts/render_flowchart.ps1` — PowerShell script that will call `dot` if available or print install instructions and point to the Python fallback.
- `scripts/generate_flowchart_text_image.py` — Python fallback (Pillow-based) that renders a textual flowchart PNG at `docs/flowchart_text_fallback.png`.

PowerShell usage (Windows):

```powershell
.\scripts\render_flowchart.ps1
# or run the python fallback directly
python scripts/generate_flowchart_text_image.py
```

Both methods write images into `docs/` for quick preview. The Graphviz approach produces the true DOT layout; the fallback is a readable textual image that doesn't rely on `dot`.


## Flowchart Node Mapping (Notebook Cells)

- Cell 1: Markdown intro (project overview; optional) — not pictured as a node but important context.
- Cell 2: Imports & reproducibility
- Cell 3: Configuration (ASSAY, DATA_ROOT; Colab auto-mount)
- Cell 4: Data loading & preprocessing
  - Sanitize negative fingerprints
  - Split dense (0-800) and sparse (801-1643)
  - Test file `S_{ASSAY}_te.csv`
- Cell 5: Model definitions
  - `DenseEncoder`, `SparseEncoder`, `FourierKANFusion`, `DeepADR_KAN`
- Cell 6: Training utilities
  - `train_one_fold`, `compute_metrics` including early stopping, scheduler
- Cell 7: 5-fold cross-validation loop
  - Per-fold scaling; fold training; logs and fold metrics
- Cell 8: Metrics summary & CSV export
  - `kan_cv_results.csv`, `kan_predictions.csv`, `kan_summary.csv`
- Cell 9: (Optional) Benchmarks loader
  - Reads `tox21_benchmarks.csv` for winner metrics; DeepTox entry is prefilled
- Cell 10: Comparison plotting
  - Bar plots across metrics, per-fold line AUC overlaying benchmarks
- Cell 11: Markdown footer — usage & how to add benchmarks


## ASCII flowchart (textual)

Start --> Imports
  --> Config (ASSAY & DATA_ROOT)
  --> Data Loading (clean negatives, split modalities)
  --> Model Definitions
  --> Training Utilities (train_one_fold, metrics)
  --> 5-fold CV (per-fold scaling)
  --> Metrics summary & CSV
  --> Comparison Plotting (uses `tox21_benchmarks.csv`)
  --> Export Figures & CSVs --> End


## Notes & Further Suggestions

- To add new baseline models, edit `tox21_benchmarks.csv` in the repo root with `Assay,Model,Metric,Value` rows.
- If using Google Colab: set `IN_COLAB=True` in the config cell and the `DATA_ROOT` will auto-open your mounted drive.
- If you prefer a .png flowchart commit, run the Graphviz command above and commit the output to `docs/` for convenience.

