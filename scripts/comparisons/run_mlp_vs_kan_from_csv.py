#!/usr/bin/env python3
"""
Compare MLP results in Book1.csv with DeepADR-KAN results in tox21_metrics_insights.csv.
Outputs: merged CSV, grouped bar chart, line plot, and delta table.
"""
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

sns.set(style='whitegrid', context='notebook')

ROOT = Path(__file__).parent
MLP_PATH = ROOT / 'Book1.csv'
KAN_PATH = ROOT / 'tox21_metrics_insights.csv'

# --- helpers ---
def norm_assay(s: str) -> str:
    if s is None:
        return None
    s2 = str(s).strip()
    rep = {
        'NR_Ahr': 'NR.AhR', 'NR_AHR': 'NR.AhR', 'NR.Ahr': 'NR.AhR', 'NR-AhR': 'NR.AhR', 'NR AhR': 'NR.AhR',
        'NR_AR_LBD': 'NR.AR.LBD', 'NR-AR-LBD': 'NR.AR.LBD', 'NR AR LBD': 'NR.AR.LBD',
        'NR_AR': 'NR.AR', 'NR-AR': 'NR.AR', 'NR AR': 'NR.AR',
        'NR_ER_LBD': 'NR.ER.LBD', 'NR-ER-LBD': 'NR.ER.LBD', 'NR ER LBD': 'NR.ER.LBD',
        'NR_ER': 'NR.ER', 'NR-ER': 'NR.ER', 'NR ER': 'NR.ER',
        'NR_Aromatase': 'NR.Aromatase', 'NR-Aromatase': 'NR.Aromatase',
        'NR_PPARgamma': 'NR.PPARg', 'NR-PPARgamma': 'NR.PPARg', 'NR_PPARg': 'NR.PPARg',
        'SR_MMP': 'SR.MMP', 'SR-MMP': 'SR.MMP', 'SR MMP': 'SR.MMP',
        'SR_HSE': 'SR.HSE', 'SR-HSE': 'SR.HSE', 'SR HSE': 'SR.HSE',
        'SR_p53': 'SR.p53', 'SR-p53': 'SR.p53', 'SR p53': 'SR.p53',
        'SR_ATAD5': 'NR.ATAD5', 'ATAD5': 'NR.ATAD5', 'NR_ATAD5': 'NR.ATAD5',
        'SR_ARE': 'NR.ARE', 'NR_ARE': 'NR.ARE', 'SR-ARE': 'NR.ARE', 'NR-ARE': 'NR.ARE'
    }
    return rep.get(s2, s2)

# Try robustly reading Book1.csv (may be odd-encoded or Excel disguised)
def load_book1(path: Path) -> pd.DataFrame:
    encodings = ['utf-8', 'utf-16', 'latin1']
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    # Fallback: try read_excel. Many such files embed headers in first data row.
    try:
        # First try with default header; some files place actual headers in first data row
        df0 = pd.read_excel(path, header=0)
        # If the first row looks like a header (contains strings like 'DATASET'/'AUC_ROC'), promote it
        if any(isinstance(x, str) and ('AUC' in x or 'DATASET' in x or 'F1' in x) for x in df0.iloc[0].tolist()):
            hdr = df0.iloc[0].fillna('')
            df0 = df0.iloc[1:].reset_index(drop=True)
            df0.columns = [str(c).strip() if str(c).strip() != '' else f'col_{i}' for i, c in enumerate(hdr)]
            return df0
        # else return as-is
        return df0
    except Exception as e:
        raise RuntimeError(f"Failed to read {path}: {e}")

# Detect column by name variants

def find_col(cols, candidates):
    norm = {c: c for c in cols}
    def key(s):
        return str(s).lower().replace(' ', '').replace('_', '').replace('-', '')
    lookup = {key(c): c for c in cols}
    for cand in candidates:
        k = key(cand)
        if k in lookup:
            return lookup[k]
    # fuzzy search
    for c in cols:
        if any(k in key(c) for k in [key(x) for x in candidates]):
            return c
    return None

# Load MLP
mlp_df_raw = load_book1(MLP_PATH)
mlp_df_raw = mlp_df_raw.dropna(how='all', axis=1).dropna(how='all', axis=0)

assay_col = find_col(mlp_df_raw.columns, ['DATASET','Assay','Dataset','Name'])
auc_col = find_col(mlp_df_raw.columns, ['AUC','AUC_ROC','AUC-ROC','ROC_AUC','ROC-AUC','AUC ROC'])
# Heuristics if not found
if assay_col is None:
    assay_col = mlp_df_raw.columns[0]
if auc_col is None:
    # choose the column with most numeric-like entries (excluding the first column)
    candidates = [c for c in mlp_df_raw.columns[1:]]
    best_c, best_score = None, -1
    for c in candidates:
        s = pd.to_numeric(mlp_df_raw[c], errors='coerce')
        score = s.notna().mean()
        if score > best_score:
            best_c, best_score = c, score
    auc_col = best_c
if assay_col is None or auc_col is None:
    raise SystemExit(f"Could not detect assay/AUC columns in Book1.csv. Columns found: {list(mlp_df_raw.columns)}")

# Some files store assay as filenames like 'S_NR.AhR_te.csv'; parse into canonical assay names
def file_to_assay(v: str) -> str:
    if pd.isna(v):
        return None
    s = str(v).strip()
    s = s.replace('\\', '/').split('/')[-1]
    if s.startswith('S_'):
        s = s[2:]
    s = s.replace('_te.csv','').replace('_tr.csv','').replace('.csv','')
    s = s.replace('PPAR.gamma','PPARg')
    # Normalize separators
    s = s.replace('_','.')
    # Fix known mappings
    mapping = {
        'SR.ARE': 'NR.ARE',  # SR.ARE is actually NR.ARE in Tox21
        'SR.ATAD5': 'NR.ATAD5',  # SR.ATAD5 is actually NR.ATAD5
    }
    assay = mapping.get(s, s)
    return norm_assay(assay)

mlp_df = mlp_df_raw[[assay_col, auc_col]].copy()
mlp_df.columns = ['AssayRaw','MLP_AUC']
mlp_df['Assay'] = mlp_df['AssayRaw'].map(file_to_assay)
# Convert AUC to float (handle percent strings like '84.8%' or scaled 0-1)
mlp_df['MLP_AUC'] = pd.to_numeric(mlp_df['MLP_AUC'].astype(str).str.replace('%','', regex=False), errors='coerce')
# Drop rows with missing AUC
mlp_df = mlp_df.dropna(subset=['MLP_AUC'])
# Average if same assay appears multiple times (train + test splits)
mlp_df = mlp_df.groupby('Assay', as_index=False)['MLP_AUC'].mean()
# If values look like 0-1, scale to 0-100 for consistency with insights percents; else keep as is.
if mlp_df['MLP_AUC'].dropna().between(0,1).mean() > 0.8:
    mlp_df['MLP_AUC'] = mlp_df['MLP_AUC'] * 100.0

# Load KAN insights
kan_df = pd.read_csv(KAN_PATH)
kan_df = kan_df.dropna(how='all', axis=1).dropna(how='all', axis=0)
kan_assay_col = find_col(kan_df.columns, ['DATASET','Assay'])
kan_auc_col = find_col(kan_df.columns, ['AUC_ROC','AUC-ROC','ROC_AUC','ROC-AUC','AUC'])
if kan_assay_col is None or kan_auc_col is None:
    raise SystemExit(f"Could not detect assay/AUC columns in tox21_metrics_insights.csv. Columns found: {list(kan_df.columns)}")

kan_df = kan_df[[kan_assay_col, kan_auc_col]].copy()
kan_df.columns = ['Assay','KAN_AUC']
kan_df['Assay'] = kan_df['Assay'].map(norm_assay)
kan_df['KAN_AUC'] = pd.to_numeric(kan_df['KAN_AUC'], errors='coerce')
# KAN file is 0-1 scale per earlier snapshot → convert to %
if kan_df['KAN_AUC'].dropna().between(0,1).mean() > 0.8:
    kan_df['KAN_AUC'] = kan_df['KAN_AUC'] * 100.0

# Merge
merged = pd.merge(mlp_df, kan_df, on='Assay', how='inner')
merged = merged.dropna(subset=['MLP_AUC','KAN_AUC'])
merged = merged.sort_values('Assay')

# Deltas
merged['Delta_AUC'] = (merged['KAN_AUC'] - merged['MLP_AUC']).round(2)

# Save table
merged.to_csv(ROOT / 'mlp_vs_kan_book1_merged.csv', index=False)

print('✅ Loaded rows:')
print(merged.to_string(index=False))
print()
print(f"Mean AUC (MLP): {merged['MLP_AUC'].mean():.2f}% | Mean AUC (KAN): {merged['KAN_AUC'].mean():.2f}% | Δ: {(merged['KAN_AUC'].mean()-merged['MLP_AUC'].mean()):+.2f}%")

# Plots
plt.figure(figsize=(14,6))
sns.barplot(data=merged, x='Assay', y='MLP_AUC', label='MLP', color='#FF6B6B', alpha=0.8)
sns.barplot(data=merged, x='Assay', y='KAN_AUC', label='Sparse Modality KAN', color='#4ECDC4', alpha=0.8)
plt.ylabel('ROC-AUC (%)')
plt.title('MLP vs Sparse Modality KAN — ROC-AUC by Assay')
plt.legend()
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(ROOT / 'mlp_vs_kan_book1_bars.png', dpi=300, bbox_inches='tight')
print('✅ Saved: mlp_vs_kan_book1_bars.png')

plt.figure(figsize=(12,4))
assays = merged['Assay'].tolist()
plt.plot(assays, merged['MLP_AUC'], marker='o', label='MLP', color='#FF6B6B')
plt.plot(assays, merged['KAN_AUC'], marker='s', label='Sparse Modality KAN', color='#4ECDC4')
plt.ylabel('ROC-AUC (%)')
plt.title('MLP vs Sparse Modality KAN — ROC-AUC (Line)')
plt.xticks(rotation=30, ha='right')
plt.legend()
plt.tight_layout()
plt.savefig(ROOT / 'mlp_vs_kan_book1_lines.png', dpi=300, bbox_inches='tight')
print('✅ Saved: mlp_vs_kan_book1_lines.png')

# Delta heatmap-ready table
delta = merged[['Assay','Delta_AUC']].set_index('Assay').T
plt.figure(figsize=(10,2.8))
sns.heatmap(delta, annot=True, fmt='.2f', cmap='RdYlGn', center=0, cbar_kws={'label':'Δ AUC (%)'})
plt.title('Δ AUC (KAN - MLP) by Assay')
plt.tight_layout()
plt.savefig(ROOT / 'mlp_vs_kan_book1_delta_heatmap.png', dpi=300, bbox_inches='tight')
print('✅ Saved: mlp_vs_kan_book1_delta_heatmap.png')
