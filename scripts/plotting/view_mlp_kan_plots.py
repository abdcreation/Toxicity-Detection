import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path

# Load all comparison plots
plots = [
    'mlp_vs_kan_comparison_bars.png',
    'mlp_vs_kan_improvement.png', 
    'mlp_vs_kan_radar.png'
]

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('MLP vs DeepADR-KAN: Complete Comparison', fontsize=16, fontweight='bold')

for ax, plot_file in zip(axes, plots):
    if Path(plot_file).exists():
        img = mpimg.imread(plot_file)
        ax.imshow(img)
        ax.axis('off')
        title = plot_file.replace('mlp_vs_kan_', '').replace('.png', '').replace('_', ' ').title()
        ax.set_title(title, fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('mlp_vs_kan_all_plots.png', dpi=300, bbox_inches='tight')
print("✅ Saved combined view: mlp_vs_kan_all_plots.png")
plt.show()
