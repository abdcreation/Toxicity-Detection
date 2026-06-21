from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

DOC_PATH = 'METHODS_MATH_KAN.docx'

text_blocks = [
    ('Title', 'Mathematical Formulation — Sparse Modality KAN'),
    ('Heading', 'Notation'),
    ('Normal', 'n: number of samples\nd: total number of features per sample\nd_D = 801: number of dense features (indices 0..800)\nd_S = d - d_D: number of sparse fingerprint features (indices 801..end)\nX \in R^{n x d}: full feature matrix. We write X = [X^{(D)} | X^{(S)}], where X^{(D)} \in R^{n x d_D} and X^{(S)} \in R^{n x d_S}\ny \in {0,1}^n: binary labels (0 = non-toxic, 1 = toxic)'),
    ('Heading', 'Preprocessing (Operations)'),
    ('Normal', 'Negative clipping (elementwise):\n  X <- max(X, 0)\n\nSparse fingerprint transform (elementwise log1p):\n  X^{(S)} <- log(1 + X^{(S)})\n\nDense feature MinMax (per-fold):\n  x~_{ij}^{(D)} = (x_{ij}^{(D)} - m_j) / (M_j - m_j + epsilon)'),
    ('Heading', 'Encoders and Fusion'),
    ('Normal', 'Dense encoder output: h^{(D)} = phi(W_D x^{(D)} + b_D)  (dim: 256)\nSparse encoder output: h^{(S)} = phi(W_S x^{(S)} + b_S) (dim: 256)\nConcatenate: z = [h^{(D)} ; h^{(S)}] in R^{512}'),
    ('Normal', 'Fourier KAN fusion (per-dimension):\nLet b = W_f z + b_f in R^{d_f}. For each i:') ,
    ('Code', 'F_i(z) = a_{0,i} + sum_{n=1}^N ( a_{n,i} cos(n b_i) + c_{n,i} sin(n b_i) ) + b_i'),
    ('Normal', 'Fused vector f = F(z) in R^{d_f}. Then apply BatchNorm and Dropout.'),
    ('Heading', 'Classification Head and Loss'),
    ('Normal', 'Logits: l = w^T f + c\nProbability: p = sigma(l) = 1/(1+exp(-l))\nWeighted BCE loss with pos_weight = n_- / max(n_+,1):\nL = -1/n sum_i ( pos_weight * y_i log p_i + (1-y_i) log(1-p_i) )'),
    ('Heading', 'Metrics and Statistical Testing'),
    ('Normal', 'TPR = TP/(TP + FN)\nFPR = FP/(FP + TN)\nAUC: area under ROC; report mean ± std across CV folds\nUse Wilcoxon signed-rank test for paired per-fold AUC comparisons.'),
    ('Heading', 'Fourier KAN: Gradients (Appendix)'),
    ('Normal', 'Notation: z in R^{d_z}; b = W_f z + b_f in R^{d_f}; g = \nabla_f L in R^{d_f}.'),
    ('Code', 'dF_i/db_i = 1 + sum_{n=1}^N ( -n a_{n,i} sin(n b_i) + n c_{n,i} cos(n b_i) )'),
    ('Code', 'dL/da_{n} = g \odot cos(n b)\ndL/dc_{n} = g \odot sin(n b)\ndL/da_0 = g'),
    ('Code', 'dL/dW_f = ( J(b) \odot g ) z^T\ndL/db_f = J(b) \odot g\ndL/dz = W_f^T ( J(b) \odot g )'),
    ('Normal', 'Implementation notes: cache sin/cos, init coefficients small (N(0,0.02)), use gradient clipping and weight decay. Compute sin/cos once per forward pass and vectorize for GPU efficiency.'),
]


def add_paragraph(doc, style, text):
    p = doc.add_paragraph()
    if style == 'Title':
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(16)
        p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    elif style == 'Heading':
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(12)
    elif style == 'Code':
        run = p.add_run(text)
        run.font.name = 'Courier New'
        run.font.size = Pt(10)
    else:
        run = p.add_run(text)
        run.font.size = Pt(11)


if __name__ == '__main__':
    doc = Document()
    for style, text in text_blocks:
        add_paragraph(doc, style, text)
    doc.save(DOC_PATH)
    print('Saved', DOC_PATH)
