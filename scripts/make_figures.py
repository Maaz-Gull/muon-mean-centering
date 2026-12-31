"""Make Figures 1-6 of the paper from the saved result files (no hand-typed values).

Usage (from the repository root):  python scripts/make_figures.py
"""
import json, os, numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = "figures"; os.makedirs(OUT, exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
TXT, GRID = "#191919", "#d9d9d9"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": "#888888",
                     "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "pdf.fonttype": 42})
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.close(fig)

def bars(ax, groups, series, colors, labels, errs=None, width=0.26):
    x = np.arange(len(groups)); k = len(series)
    for j, (vals, col, lab) in enumerate(zip(series, colors, labels)):
        off = (j - (k - 1) / 2) * (width + 0.02)
        ax.bar(x + off, vals, width, color=col, label=lab, yerr=(errs[j] if errs else None), capsize=2,
               error_kw={"lw": 0.8, "ecolor": "#555555"}, edgecolor="white", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.axhline(0, color="#888888", lw=0.8)

# ---- Fig 1: 16-workload log speed-up  (resFinal/results_final.json)
F = json.load(open("results/01_workloads/results_final.json"))
spd = {k.replace("longtail", "LT").replace("noise20", "noise"): v["speedup"] for k, v in F.items()}
fam = lambda n: ("Convolutional (CNN, ResCNN)" if n.startswith(("CNN", "ResCNN"))
                 else "Transformer (ViT, GPT)" if n.startswith(("ViT", "GPT")) else "MLP")
col = {"MLP": C1, "Transformer (ViT, GPT)": C2, "Convolutional (CNN, ResCNN)": C3}
items = sorted(spd.items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(6.2, 4.2)); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
for i, (n, v) in enumerate(items): ax.barh(i, v, 0.7, color=col[fam(n)], edgecolor="white")
ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _ in items], fontsize=7.5)
ax.set_xlabel("Log speed-up of Muon over AdamW (training loss)")
ax.legend(handles=[Patch(color=c, label=f) for f, c in col.items()], frameon=False, loc="lower right", fontsize=8)
save(fig, "fig1_workloads")

# ---- Fig 2: gap with none / GN / BN  (resNorm/results_norm_partial.json); SD over 5 seeds as in Table 1
N = json.load(open("results/02_norm_ablation/results_norm_partial.json"))
keys = [("CNN", "cifar10"), ("CNN", "cifar100"), ("ResCNN", "cifar10"), ("ResCNN", "cifar100")]
g2 = ["CNN\nCIFAR-10", "CNN\nCIFAR-100", "ResCNN\nCIFAR-10", "ResCNN\nCIFAR-100"]
def gap(a, n, d):
    r = N[f"{a}-{n}-{d}"]; x = np.array(r["test_muon"]) - np.array(r["test_adam"]); return x.mean(), x.std()
S2 = {n: list(zip(*[gap(a, n, d) for a, d in keys])) for n in ["none", "gn", "bn"]}
fig, ax = plt.subplots(figsize=(6.2, 3.0))
bars(ax, g2, [S2["none"][0], S2["gn"][0], S2["bn"][0]], [C1, C3, C2],
     ["No normalization", "GroupNorm (8 groups)", "BatchNorm"], [S2["none"][1], S2["gn"][1], S2["bn"][1]])
ax.set_ylabel("Muon − AdamW (test accuracy)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
save(fig, "fig2_bn_vs_gn")

# ---- Fig 3: what part of BN helps AdamW  (resBnd/results_bnd.json)
B = json.load(open("results/04_bn_decomposition/results_bnd.json")); vk = ["bn", "bn_center", "bn_scale", "bn_detach", "in", "gn8"]
gain = lambda a: [np.mean(B[f"{a}-{v}-cifar100"]["test_adam"]) - np.mean(B[f"{a}-none-cifar100"]["test_adam"]) for v in vk]
g3 = ["BatchNorm", "Centering\nonly", "Scaling\nonly", "Detached\nstatistics", "Instance\nNorm", "GroupNorm\n(8)"]
fig, ax = plt.subplots(figsize=(6.2, 3.0))
bars(ax, g3, [gain("CNN"), gain("ResCNN")], [C1, C2], ["CNN", "ResCNN"], width=0.36)
ax.set_ylabel("Gain of AdamW from the layer\n(test accuracy, CIFAR-100)"); ax.legend(frameon=False, fontsize=8)
save(fig, "fig3_decomposition")

# ---- Fig 4: mean-direction fractions  (resDD/results_dd_final.json)
R = json.load(open("results/05_mean_direction/results_dd_final.json"))["ROWS"]
order = ["none", "bn_scale", "bn_detach", "gn8", "in", "bn_center", "bn"]
lab = {"none": "None", "bn_scale": "Scaling only", "bn_detach": "Detached stats", "gn8": "GroupNorm (8)",
       "in": "InstanceNorm", "bn_center": "Centering only", "bn": "BatchNorm"}
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
for ax, arch in zip(axs, ["CNN", "ResCNN"]):
    rows = {r["norm"]: r for r in R if r["arch"] == arch}
    bars(ax, [lab[o] for o in order], [[rows[o][f] for o in order] for f in ["g_frac", "upd_adam", "upd_muon"]],
         [C1, C2, C3], ["Gradient", "AdamW update", "Muon update"])
    ax.set_yscale("log"); ax.set_ylim(0.005, 1); ax.set_title(arch, fontsize=9)
    ax.tick_params(axis="x", labelsize=7); plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
axs[0].set_ylabel("Fraction of energy along\nthe mean input direction")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
save(fig, "fig4_mean_fraction")

# ---- Fig 5: gap closed by gradient projections  (resProj/results_proj_final.json)
S = json.load(open("results/06_interventions/results_proj_final.json"))["SUM"]
closed = lambda a: [100 * S[f"{a}-{m}"]["gain_over_adamw"] / S[f"{a}-adamw"]["gap_to_muon"] for m in ["adamw_gc", "adamw_kmean", "adamw_mu"]]
fig, ax = plt.subplots(figsize=(5.2, 2.8))
bars(ax, ["Gradient\ncentralization", "Kernel-mean\nprojection", "Data-mean\nprojection"],
     [closed("CNN"), closed("ResCNN")], [C1, C2], ["CNN", "ResCNN"], width=0.36)
ax.set_ylabel("Gap to Muon closed (%)"); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_ylim(-40, 105)
ax.axhline(100, color="#888888", lw=0.8, ls="--"); ax.text(2.45, 101, "Muon level", ha="right", va="bottom", fontsize=7.5, color="#666666")
save(fig, "fig5_interventions")

# ---- Fig 6: ResNet-18  (resRob/results_rob.json), mean of 2 seeds
RB = json.load(open("results/07_resnet18/results_rob.json"))["final"]
acc = lambda k: np.mean([r["test"] for r in RB[k]["runs"].values()])
data = {ds: {lb: [acc(f"{dk}-{nk}-{m}") for m in ["adamw", "adamw_dct", "muon"]]
             for lb, nk in [("None (SkipInit)", "none"), ("BatchNorm", "bn")]}
        for ds, dk in [("CIFAR-100", "cifar100"), ("CIFAR-10", "cifar10")]}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax, (ds, d) in zip(axs, data.items()):
    groups = list(d); x = np.arange(len(groups))
    for j, (c, lb) in enumerate(zip([C1, C2, C3], ["AdamW", "AdamW + DCT", "Muon"])):
        ax.plot(x + (j - 1) * 0.18, [d[k][j] for k in groups], "o", ms=8, color=c, label=lb,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_xlim(-0.5, 1.5)
    lo = min(min(v) for v in d.values()); hi = max(max(v) for v in d.values()); pad = (hi - lo) * 0.15
    ax.set_ylim(lo - pad, hi + pad); ax.set_title(f"ResNet-18, {ds}", fontsize=9)
axs[0].set_ylabel("Test accuracy")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
save(fig, "fig6_resnet18")

# ---- print every plotted number for checking against the paper tables
print("F1", {k: round(v, 2) for k, v in spd.items()})
print("F2", {n: np.round(S2[n][0], 3).tolist() for n in S2}, {n: np.round(S2[n][1], 3).tolist() for n in S2})
print("F3", np.round(gain("CNN"), 3).tolist(), np.round(gain("ResCNN"), 3).tolist())
print("F5", np.round(closed("CNN")).tolist(), np.round(closed("ResCNN")).tolist())
print("F6", {d: {k: np.round(v, 3).tolist() for k, v in x.items()} for d, x in data.items()})
