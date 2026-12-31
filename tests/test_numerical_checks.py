"""Numerical checks of the statements "we verified numerically that ..." in the paper.

The checks load the definitions directly from the notebooks (no copy of the code), run on
small random tensors on the CPU, and need no dataset download.

Usage (from the repository root):  python tests/test_numerical_checks.py   (or: pytest tests/)
"""
import json, os, tempfile
import numpy as np
import torch

NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks")
os.chdir(tempfile.mkdtemp())   # the notebook setup cells create figure folders; keep them out of the repository

def load_cells(name):
    nb = json.load(open(os.path.join(NB, name)))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

def setup(name, def_cells, data_classes=100):
    """Run the setup cell (QUICK mode) and the given definition cells of a notebook."""
    cells = load_cells(name); g = {}
    exec(cells[0].replace("QUICK = False", "QUICK = True"), g)
    X = torch.rand(64, 3, 32, 32); y = torch.randint(0, data_classes, (64,))
    g["DATA"] = {"cifar100": (X, y, X[:16], y[:16]), "cifar10": (X, y % 10, X[:16], y[:16] % 10)}
    for i in def_cells: exec(cells[i], g)
    return g

# ------------------------------------------------------------------ Section 6
def test_batchnorm_variants():
    g = setup("04_bn_decomposition.ipynb", [2, 3, 4]); nn = g["nn"]; BSN = g["BatchStatNorm"]
    torch.manual_seed(0); x = torch.randn(8, 4, 5, 5) * 3 + 2
    bn = nn.BatchNorm2d(4); det = BSN(4, "detach")
    # detached statistics: same forward output as BatchNorm ...
    assert torch.allclose(bn(x), det(x), atol=1e-5)
    # ... but the input gradient no longer sums to zero over each channel
    xx = x.clone().requires_grad_(True); bn(xx).pow(3).sum().backward(); s_bn = xx.grad.sum((0, 2, 3)).abs().max()
    xx = x.clone().requires_grad_(True); det(xx).pow(3).sum().backward(); s_det = xx.grad.sum((0, 2, 3)).abs().max()
    assert s_bn < 1e-3 and s_det > 1e-1
    # centering only: zero channel means, variance unchanged
    c = BSN(4, "center")(x)
    assert c.mean((0, 2, 3)).abs().max() < 1e-5 and torch.allclose(c.var((0, 2, 3)), x.var((0, 2, 3)), atol=1e-4)
    # scaling only: unit uncentered second moment
    s = BSN(4, "scale")(x)
    assert torch.allclose((s * s).mean((0, 2, 3)), torch.ones(4), atol=1e-3)

# ------------------------------------------------------------------ Section 9
def test_gradient_interventions():
    g = setup("06_interventions.ipynb", [2, 3, 4, 5]); nn = g["nn"]; F = g["F"]; project = g["project_grad"]
    torch.manual_seed(0)
    conv = nn.Conv2d(4, 5, 3, padding=1, bias=False); x = torch.rand(8, 4, 6, 6)
    tr = g["MeanTracker"](conv, [conv.weight])
    out = conv(x); w = torch.randn_like(out); (out * w).sum().backward(); G = conv.weight.grad.clone()
    # mean-signal removal equals the gradient computed from explicitly centered inputs
    project(conv.weight, "cin", tr.means[0], tr.sums[0]); Gc = conv.weight.grad.clone()
    A = F.unfold(x, 3, padding=1); Am = A - A.mean((0, 2), keepdim=True)
    Gref = torch.einsum("nol,nkl->ok", w.reshape(8, 5, -1), Am).reshape_as(G)
    assert torch.allclose(Gc, Gref, atol=1e-5) and (G - Gc).norm() > 1e-3
    # data-mean projection: every row becomes orthogonal to the mean patch
    conv.weight.grad = G.clone(); m = tr.means[0]; project(conv.weight, "mu", m)
    assert (conv.weight.grad.view(5, -1) @ (m / m.norm())).abs().max() < 1e-6 * G.norm()
    # kernel-mean projection: zero spatial mean; 1x1 kernels unchanged
    conv.weight.grad = G.clone(); project(conv.weight, "kmean")
    assert conv.weight.grad.mean((2, 3)).abs().max() < 1e-5 * G.abs().max()
    c1 = nn.Conv2d(4, 5, 1, bias=False); c1.weight.grad = torch.randn_like(c1.weight); g1 = c1.weight.grad.clone()
    project(c1.weight, "kmean"); assert torch.equal(g1, c1.weight.grad)
    for h in tr.hooks: h.remove()

# ------------------------------------------------------------------ Section 10
def test_dct_reparameterization():
    cells = load_cells("07_resnet18.ipynb"); g = {}
    exec(cells[0].replace("QUICK = False", "QUICK = True"), g)
    c1 = cells[1]; exec(c1.split("DATA = {}")[0] + "\n" + c1[c1.index("def augment"):], g)
    exec(cells[2], g)
    D = g["dct_matrix"](3); assert torch.allclose(D @ D.T, torch.eye(3), atol=1e-6)
    torch.manual_seed(0)
    c = g["Conv"](4, 5, 3, dct=False); cd = g["Conv"](4, 5, 3, dct=True)
    cd.theta.data = torch.einsum("ux,oixy,vy->oiuv", cd.D, c.weight.data, cd.D)   # Theta = D K D^T
    z = torch.randn(2, 4, 8, 8); assert torch.allclose(c(z), cd(z), atol=1e-5)
    m = g["ResNet18"](100, "bn")
    assert abs(sum(p.numel() for p in m.parameters()) / 1e6 - 11.2) < 0.1

# ------------------------------------------------------------------ Section 8
def test_propositions():
    rng = np.random.default_rng(0)
    # Proposition 1: an orthogonalized matrix puts at most 1/r of its energy on any direction
    for m, d in [(32, 288), (64, 576), (128, 64)]:
        M = rng.standard_normal((m, d)) + 5 * np.outer(rng.standard_normal(m), np.abs(rng.standard_normal(d)))
        U, _, Vt = np.linalg.svd(M, full_matrices=False); O = U @ Vt; r = O.shape[0] if m < d else d
        V = rng.standard_normal((d, 200)); V /= np.linalg.norm(V, axis=0)
        frac = (np.linalg.norm(O @ V, axis=0) ** 2) / np.linalg.norm(O) ** 2
        assert frac.max() <= 1 / r + 1e-12
    # Proposition 2: sign(a mu^T + E) = sign(a) 1^T and the cos^2 formula with its lower bound
    a = rng.standard_normal(20); mu = rng.uniform(1, 3, 50)
    E = rng.uniform(-1, 1, (20, 50)) * 0.99 * np.abs(np.outer(a, mu))
    S = np.sign(np.outer(a, mu) + E); assert np.array_equal(S, np.outer(np.sign(a), np.ones(50)))
    mh = mu / np.linalg.norm(mu); frac = np.linalg.norm(S @ mh) ** 2 / np.linalg.norm(S) ** 2
    assert np.isclose(frac, mu.sum() ** 2 / (50 * (mu ** 2).sum()))
    assert frac >= 4 * mu.min() * mu.max() / (mu.min() + mu.max()) ** 2
    # Proposition 3: centering through the batch mean removes the term n * mean(delta) * mean(a)^T
    W = torch.randn(6, 10, requires_grad=True); A = torch.rand(32, 10) + 0.5; T = torch.randn(32, 6)
    Z = A @ W.T; Zc = Z - Z.mean(0, keepdim=True); (Zc * T).sum().backward()
    # here dL/dZc = T, so the gradient must be T^T (A - mean(A))
    assert torch.allclose(W.grad, T.T @ (A - A.mean(0)), atol=1e-4)
    # detached batch mean: the gradient is T^T A and the mean term returns
    W.grad = None; Z = A @ W.T; Zd = Z - Z.mean(0, keepdim=True).detach(); (Zd * T).sum().backward()
    assert torch.allclose(W.grad, T.T @ A, atol=1e-4)
    assert not torch.allclose(T.T @ A, T.T @ (A - A.mean(0)), atol=1e-2)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"[ok] {name}")
    print("all numerical checks passed")
