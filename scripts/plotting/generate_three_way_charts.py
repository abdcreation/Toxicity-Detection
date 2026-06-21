#!/usr/bin/env python3
"""Generate 3-way ROC-AUC charts for Sparse Modality KAN vs DeepTox vs AMAZIZ."""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / '' / 'tox21_4way_comparison_data.csv'

# Output paths
BAR_PNG = ROOT / 'three_way_bars.png'
LINE_PNG = ROOT / 'three_way_lines.png'

# Label and color setup
METHOD_ORDER = ['Sparse Modality KAN', 'DeepTox', 'AMAZIZ']
PALETTE = {
    'Sparse Modality KAN': '#F94144',
    'DeepTox': '#F4A261',
    'AMAZIZ': '#2A9D8F',
}

# Assay order (NR then SR)
ASSAY_ORDER = [
    'NR.AhR','NR.AR','NR.AR.LBD','NR.ER','NR.ER.LBD','NR.PPARg','NR.Aromatase',
    'SR.ARE','SR.ATAD5','SR.HSE','SR.MMP','SR.p53'
]

# Read source
if not SRC.exists():
    raise SystemExit(f'Source CSV not found: {SRC}')

df = pd.read_csv(SRC)

# Normalize assay labels
rename_map = {
    'NR.ARE': 'SR.ARE',
    'NR.ATAD5': 'SR.ATAD5',
}
df['Assay'] = df['Assay'].replace(rename_map)

# Keep only needed columns and rename methods
expected_cols = {'Assay', 'Our_Method', 'AMAZIZ', 'DeepTox_Researchers'}
missing = expected_cols - set(df.columns)
if missing:
    raise SystemExit(f'Missing columns in source: {missing}')

sub = df[['Assay', 'Our_Method', 'AMAZIZ', 'DeepTox_Researchers']].rename(columns={
    'Our_Method': 'Sparse Modality KAN',
    'DeepTox_Researchers': 'DeepTox',
})

# Reorder assays
sub = sub.set_index('Assay').reindex(ASSAY_ORDER).reset_index()

# Melt for plotting
melted = sub.melt(id_vars='Assay', value_vars=METHOD_ORDER, var_name='Method', value_name='ROC_AUC')

# Plot settings
sns.set_theme(style='whitegrid', context='talk')

# Grouped bar plot
plt.figure(figsize=(16, 7))
ax = sns.barplot(data=melted, x='Assay', y='ROC_AUC', hue='Method', palette=PALETTE, order=ASSAY_ORDER, hue_order=METHOD_ORDER)
ax.set_title('3-Way ROC-AUC Comparison', fontsize=18, weight='bold')
ax.set_ylabel('ROC-AUC')
ax.set_xlabel('Assay')
ax.set_ylim(0.70, 1.0)
plt.xticks(rotation=30, ha='right')
plt.legend(title=None)
plt.tight_layout()
plt.savefig(BAR_PNG, dpi=300)
plt.close()

# Line plot
plt.figure(figsize=(16, 7))
ax = sns.lineplot(data=melted, x='Assay', y='ROC_AUC', hue='Method', style='Method', markers=True, dashes=False,
                  palette=PALETTE, hue_order=METHOD_ORDER, sort=False)
ax.set_title('3-Way ROC-AUC Trends by Assay', fontsize=18, weight='bold')
ax.set_ylabel('ROC-AUC')
ax.set_xlabel('Assay')
ax.set_ylim(0.70, 1.0)
plt.xticks(rotation=30, ha='right')
plt.legend(title=None)
plt.tight_layout()
plt.savefig(LINE_PNG, dpi=300)
plt.close()

print(f"✅ Saved: {BAR_PNG.name}, {LINE_PNG.name}")
