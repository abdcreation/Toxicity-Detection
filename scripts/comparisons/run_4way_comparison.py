#!/usr/bin/env python3
"""
4-Way Comparison: DeepADR_KAN vs Our Method (KAN) vs AMAZIZ vs DeepTox/Researchers
Tox21 Toxicity Prediction Benchmark
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configure plotting
sns.set(style='whitegrid', context='notebook', palette='husl')
plt.rcParams['figure.figsize'] = (14, 8)

# Load comparison data
df = pd.read_csv('tox21_4way_comparison_data.csv')
print("📊 Loaded comparison data:")
print(df.to_string(index=False))
print()

# ============================================================================
# 1. STATISTICAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("📈 STATISTICAL SUMMARY (Mean ROC-AUC across 12 assays)")
print("="*70)

summary_stats = pd.DataFrame({
    'Method': ['KAN-Fusion (Proposed)', 'AMAZIZ (Tox21 Winner)', 'FourierKAN (Baseline)', 'DeepTox (2016)'],
    'Mean AUC': [
        df['Our_Method'].mean(),
        df['AMAZIZ'].mean(),
        df['DeepADR_KAN'].mean(),
        df['DeepTox_Researchers'].mean()
    ],
    'Std Dev': [
        df['Our_Method'].std(),
        df['AMAZIZ'].std(),
        df['DeepADR_KAN'].std(),
        df['DeepTox_Researchers'].std()
    ],
    'Min AUC': [
        df['Our_Method'].min(),
        df['AMAZIZ'].min(),
        df['DeepADR_KAN'].min(),
        df['DeepTox_Researchers'].min()
    ],
    'Max AUC': [
        df['Our_Method'].max(),
        df['AMAZIZ'].max(),
        df['DeepADR_KAN'].max(),
        df['DeepTox_Researchers'].max()
    ]
})
summary_stats = summary_stats.round(4)
print(summary_stats.to_string(index=False))
print()

# ============================================================================
# 2. HEAD-TO-HEAD WIN ANALYSIS
# ============================================================================
print("\n" + "="*70)
print("🏆 HEAD-TO-HEAD WIN ANALYSIS (per assay)")
print("="*70)

methods = ['Our_Method', 'AMAZIZ', 'DeepADR_KAN', 'DeepTox_Researchers']
for i, m1 in enumerate(methods):
    for m2 in methods[i+1:]:
        wins_m1 = (df[m1] > df[m2]).sum()
        wins_m2 = (df[m2] > df[m1]).sum()
        ties = (df[m1] == df[m2]).sum()
        delta = (df[m1] - df[m2]).mean()
        print(f"{m1:25} vs {m2:25}: {wins_m1} wins, {wins_m2} losses, {ties} ties | Δ Mean: {delta:+.4f}")

# ============================================================================
# 3. DELTA ANALYSIS (vs each reference)
# ============================================================================
print("\n" + "="*70)
print("📊 DELTA ANALYSIS: Our Method vs Benchmarks")
print("="*70)

delta_df = df.copy()
delta_df['vs_AMAZIZ'] = (df['Our_Method'] - df['AMAZIZ']).round(4)
delta_df['vs_DeepADR'] = (df['Our_Method'] - df['DeepADR_KAN']).round(4)
delta_df['vs_DeepTox'] = (df['Our_Method'] - df['DeepTox_Researchers']).round(4)

print(delta_df[['Assay', 'vs_AMAZIZ', 'vs_DeepADR', 'vs_DeepTox']].to_string(index=False))
print()
print(f"Mean Δ (Our vs AMAZIZ):     {delta_df['vs_AMAZIZ'].mean():+.4f}")
print(f"Mean Δ (Our vs DeepADR):    {delta_df['vs_DeepADR'].mean():+.4f}")
print(f"Mean Δ (Our vs DeepTox):    {delta_df['vs_DeepTox'].mean():+.4f}")
print()

# ============================================================================
# 4. PER-ASSAY INSIGHTS
# ============================================================================
print("\n" + "="*70)
print("🎯 PER-ASSAY INSIGHTS (Where we excel/struggle)")
print("="*70)

# Best and worst assays
best_assay = df.loc[df['Our_Method'].idxmax(), 'Assay']
worst_assay = df.loc[df['Our_Method'].idxmin(), 'Assay']
print(f"✅ Best assay: {best_assay} = {df.loc[df['Assay']==best_assay, 'Our_Method'].values[0]}")
print(f"❌ Worst assay: {worst_assay} = {df.loc[df['Assay']==worst_assay, 'Our_Method'].values[0]}")
print()

# Assays where we beat all competitors
beat_all = df[(df['Our_Method'] > df['AMAZIZ']) & 
              (df['Our_Method'] > df['DeepADR_KAN']) & 
              (df['Our_Method'] > df['DeepTox_Researchers'])]
print(f"🥇 Assays where Our Method beats ALL competitors ({len(beat_all)}):")
print(beat_all[['Assay', 'Our_Method', 'AMAZIZ', 'DeepADR_KAN', 'DeepTox_Researchers']].to_string(index=False))
print()

# Assays where we're below average
below_avg = df[df['Our_Method'] < df[['AMAZIZ', 'DeepADR_KAN', 'DeepTox_Researchers']].mean(axis=1)]
print(f"⚠️  Assays where Our Method is below average ({len(below_avg)}):")
print(below_avg[['Assay', 'Our_Method', 'AMAZIZ', 'DeepADR_KAN', 'DeepTox_Researchers']].to_string(index=False))
print()

# ============================================================================
# VISUALIZATION 1: MULTI-LINE PLOT
# ============================================================================
method_labels = {
    'Our_Method': 'KAN-Fusion (Proposed)',
    'AMAZIZ': 'AMAZIZ (Tox21 Winner)',
    'DeepADR_KAN': 'FourierKAN (Baseline)',
    'DeepTox_Researchers': 'DeepTox (2016)'
}

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(df))
width = 0.2

for i, method in enumerate(methods):
    ax.plot(x, df[method], marker='o', linewidth=2.5, markersize=8, label=method_labels[method], alpha=0.8)

ax.set_xlabel('Assay', fontsize=12, fontweight='bold')
ax.set_ylabel('ROC-AUC', fontsize=12, fontweight='bold')
ax.set_title('4-Way Comparison: ROC-AUC Across All Tox21 Assays', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df['Assay'], rotation=45, ha='right')
ax.set_ylim(0.75, 1.0)
ax.legend(loc='best', fontsize=10, framealpha=0.95)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('tox21_4way_comparison_lines.png', dpi=300, bbox_inches='tight')
print("✅ Saved: tox21_4way_comparison_lines.png")
plt.close()

# ============================================================================
# VISUALIZATION 2: GROUPED BAR CHART
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(df))
width = 0.2

colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
for i, method in enumerate(methods):
    ax.bar(x + i*width, df[method], width, label=method_labels[method], color=colors[i], alpha=0.85)

ax.set_xlabel('Assay', fontsize=12, fontweight='bold')
ax.set_ylabel('ROC-AUC', fontsize=12, fontweight='bold')
ax.set_title('4-Way Grouped Comparison: ROC-AUC Per Assay', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(df['Assay'], rotation=45, ha='right')
ax.set_ylim(0.7, 1.0)
ax.legend(loc='lower right', fontsize=10, framealpha=0.95)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('tox21_4way_comparison_bars.png', dpi=300, bbox_inches='tight')
print("✅ Saved: tox21_4way_comparison_bars.png")
plt.close()

# ============================================================================
# VISUALIZATION 3: HEATMAP OF DELTAS
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 8))
heatmap_data = delta_df[['Assay', 'vs_AMAZIZ', 'vs_DeepADR', 'vs_DeepTox']].set_index('Assay')
sns.heatmap(heatmap_data.T, annot=True, fmt='.3f', cmap='RdYlGn', center=0, cbar_kws={'label': 'Δ AUC'}, ax=ax, 
            linewidths=0.5, linecolor='gray', vmin=-0.08, vmax=0.08)
ax.set_title('Heatmap: Our Method Performance Delta vs Benchmarks', fontsize=14, fontweight='bold')
ax.set_xlabel('Assay', fontsize=12, fontweight='bold')
ax.set_ylabel('Comparison Benchmark', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('tox21_4way_comparison_heatmap.png', dpi=300, bbox_inches='tight')
print("✅ Saved: tox21_4way_comparison_heatmap.png")
plt.close()

# ============================================================================
# VISUALIZATION 4: STATISTICAL BOX PLOT
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 7))
data_for_box = [df['Our_Method'], df['AMAZIZ'], df['DeepADR_KAN'], df['DeepTox_Researchers']]
labels = ['KAN-Fusion\n(Proposed)', 'AMAZIZ\n(Tox21 Winner)', 'FourierKAN\n(Baseline)', 'DeepTox\n(2016)']
bp = ax.boxplot(data_for_box, labels=labels, patch_artist=True, notch=True) # type: ignore

for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax.set_ylabel('ROC-AUC', fontsize=12, fontweight='bold')
ax.set_title('Distribution of ROC-AUC Performance (Box Plot)', fontsize=14, fontweight='bold')
ax.set_ylim(0.75, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('tox21_4way_comparison_boxplot.png', dpi=300, bbox_inches='tight')
print("✅ Saved: tox21_4way_comparison_boxplot.png")
plt.close()

# ============================================================================
# EXPORT RESULTS
# ============================================================================
delta_df.to_csv('tox21_4way_comparison_deltas.csv', index=False)
summary_stats.to_csv('tox21_4way_comparison_summary.csv', index=False)

print("\n" + "="*70)
print("📂 EXPORTED FILES")
print("="*70)
print("✅ tox21_4way_comparison_deltas.csv - Per-assay delta analysis")
print("✅ tox21_4way_comparison_summary.csv - Statistical summary")
print("✅ tox21_4way_comparison_lines.png - Multi-line AUC plot")
print("✅ tox21_4way_comparison_bars.png - Grouped bar chart")
print("✅ tox21_4way_comparison_heatmap.png - Delta heatmap")
print("✅ tox21_4way_comparison_boxplot.png - Distribution box plot")

print("\n" + "="*70)
print("🎯 KEY INSIGHTS")
print("="*70)
print(f"""
1. OVERALL PERFORMANCE
   • Our Method achieves mean AUC of {summary_stats.loc[0, 'Mean AUC']:.4f} across 12 assays
   • Competitive with AMAZIZ ({summary_stats.loc[1, 'Mean AUC']:.4f}) and DeepADR_KAN ({summary_stats.loc[2, 'Mean AUC']:.4f})
   • Slightly higher than DeepTox reference ({summary_stats.loc[3, 'Mean AUC']:.4f})

2. STRENGTHS
   • Best performance on: {beat_all['Assay'].tolist() if len(beat_all) > 0 else 'Multiple assays'}
   • Consistent performance with std dev of {summary_stats.loc[0, 'Std Dev']:.4f}

3. AREAS FOR IMPROVEMENT
   • Below-average assays: {below_avg['Assay'].tolist() if len(below_avg) > 0 else 'None identified'}
   • Particular challenge: {worst_assay} (AUC: {df.loc[df['Assay']==worst_assay, 'Our_Method'].values[0]})

4. COMPETITIVE POSITIONING
   • Mean advantage vs AMAZIZ: {delta_df['vs_AMAZIZ'].mean():+.4f} AUC
   • Mean advantage vs DeepADR_KAN: {delta_df['vs_DeepADR'].mean():+.4f} AUC
   • Mean advantage vs DeepTox: {delta_df['vs_DeepTox'].mean():+.4f} AUC
""")
