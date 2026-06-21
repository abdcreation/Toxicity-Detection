import os
from pathlib import Path
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Inches

ROOT = Path(__file__).parent
IMG_DIR = ROOT / 'images'
IMG_DIR.mkdir(exist_ok=True)
DOC_PATH = ROOT / 'METHODS_MATH_KAN_eq.docx'

# Equations to render (label, LaTeX)
equations = [
    ("negative_clipping", r"X \leftarrow \max(X, 0)"),
    ("log1p_sparse", r"X^{(S)} \leftarrow \log(1 + X^{(S)})"),
    ("minmax", r"\tilde{x}_{ij}^{(D)} = \frac{x_{ij}^{(D)} - m_j}{M_j - m_j + \varepsilon}"),
    ("dense_encoder", r"h^{(D)} = \phi\left(W_D x^{(D)} + b_D\right)"),
    ("sparse_encoder", r"h^{(S)} = \phi\left(W_S x^{(S)} + b_S\right)"),
    ("concat_z", r"z = [h^{(D)} ; h^{(S)}]"),
    ("fusion_b", r"b = W_f z + b_f"),
    ("fusion_F", r"F_i(z) = a_{0,i} + \sum_{n=1}^N \left( a_{n,i} \cos(n b_i) + c_{n,i} \sin(n b_i) \right) + b_i"),
    ("logits", r"\ell = w^{\top} f + c"),
    ("sigmoid", r"p = \sigma(\ell) = \frac{1}{1 + e^{-\ell}}"),
    ("pos_weight", r"\mathrm{pos\_weight} = \frac{n_-}{\max(n_+,1)}"),
    ("loss_bce", r"L = -\frac{1}{n} \sum_{i=1}^n \left(\mathrm{pos\_weight} \cdot y_i \log p_i + (1-y_i) \log(1-p_i)\right)"),
    ("dF_db", r"\frac{\partial F_i}{\partial b_i} = 1 + \sum_{n=1}^N \left( -n a_{n,i} \sin(n b_i) + n c_{n,i} \cos(n b_i) \right)"),
    ("grads_an", r"\frac{\partial \mathcal{L}}{\partial a_n} = g \odot \cos(n b),\quad \frac{\partial \mathcal{L}}{\partial c_n} = g \odot \sin(n b)"),
    ("grad_Wf", r"\frac{\partial\mathcal{L}}{\partial W_f} = ( J(b) \odot g ) z^{\top}"),
    ("grad_z", r"\frac{\partial\mathcal{L}}{\partial z} = W_f^{\top} ( J(b) \odot g )"),
]

# Render function

def render_equation(tex: str, out_path: Path, dpi=300):
    fig = plt.figure(figsize=(0.01,0.01))
    fig.text(0.01, 0.5, f"${tex}$", fontsize=22)
    plt.axis('off')
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)


if __name__ == '__main__':
    saved = []
    for name, tex in equations:
        out = IMG_DIR / f"{name}.png"
        render_equation(tex, out)
        saved.append((name, out))
        print('Saved', out)

    # Build Word doc with images
    doc = Document()
    doc.add_heading('Mathematical Formulation — Sparse Modality KAN', level=1)
    doc.add_paragraph('This document contains the main equations used in the methodology and the derivations for the Fourier KAN fusion layer.')

    for name, path in saved:
        # Friendly title
        title = name.replace('_', ' ').capitalize()
        doc.add_heading(title, level=2)
        doc.add_picture(str(path), width=Inches(6))
        doc.add_paragraph(f'Figure: {title}.')

    doc.save(DOC_PATH)
    print('Saved', DOC_PATH)
