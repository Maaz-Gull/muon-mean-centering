"""Recompute every number in Tables 1-7 of the paper from the saved result files
and compare it with the value printed in the paper.

Usage (from the repository root):  python scripts/check_tables.py
"""
import json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
load = lambda *p: json.load(open(os.path.join(ROOT, *p)))
n_ok = n_bad = 0

def check(name, value, printed, digits=3):
    """Compare value, rounded to `digits`, with the printed number."""
    global n_ok, n_bad
    ok = round(float(value), digits) == round(float(printed), digits)
    n_ok += ok; n_bad += (not ok)
    flag = "ok " if ok else "MISMATCH"
    print(f"  [{flag}] {name:<55} computed {value:+.{digits}f}  paper {printed:+.{digits}f}")

def pct(x): return 100 * x

# ---------------------------------------------------------------- Table 1
print("Table 1 / Figure 1: 16-workload study (results/01_workloads/results_final.json)")
F = load("01_workloads", "results_final.json")
spd = {k: v["speedup"] for k, v in F.items()}
fam = {"ResCNN": [k for k in spd if k.startswith("ResCNN")], "CNN": [k for k in spd if k.startswith("CNN")],
       "ViT": [k for k in spd if k.startswith("ViT")], "GPT": [k for k in spd if k.startswith("GPT")],
       "MLP": [k for k in spd if k.startswith("MLP")]}
for f, lo, hi in [("ResCNN", 1.76, 1.93), ("CNN", 1.71, 2.21), ("ViT", 0.83, 0.97), ("GPT", 0.91, 0.91), ("MLP", 0.21, 0.72)]:
    v = [spd[k] for k in fam[f]]
    check(f"{f}: smallest log speed-up", min(v), lo, 2); check(f"{f}: largest log speed-up", max(v), hi, 2)
for k, a, m in [("ResCNN-CIFAR100", 0.230, 0.503), ("CNN-CIFAR10", 0.631, 0.767), ("ViT-CIFAR10", 0.620, 0.715),
                ("GPT-Shakespeare", 1.642, 1.521), ("MLP-CIFAR10", 0.541, 0.548)]:
    check(f"{k}: AdamW", np.mean(F[k]["test_adam"]), a); check(f"{k}: Muon", np.mean(F[k]["test_muon"]), m)

# ---------------------------------------------------------------- Table 2
print("\nTable 2 / Figure 2: normalization ablation, 5 seeds (results/02_norm_ablation)")
N = load("02_norm_ablation", "results_norm_partial.json")
def gap(a, n, d):
    r = N[f"{a}-{n}-{d}"]; x = np.array(r["test_muon"]) - np.array(r["test_adam"]); return x.mean(), x.std()
T2 = {("CNN", "cifar10"): [(.062, .005), (.027, .002), 57, (.079, .006), -27],
      ("CNN", "cifar100"): [(.119, .006), (.029, .005), 75, (.105, .004), 12],
      ("ResCNN", "cifar10"): [(.155, .005), (.056, .002), 64, (.172, .004), -11],
      ("ResCNN", "cifar100"): [(.326, .014), (.131, .011), 60, (.249, .012), 24]}
for (a, d), (gn_, gb, rb, gg, rg) in T2.items():
    m0, s0 = gap(a, "none", d); mb, sb = gap(a, "bn", d); mg, sg = gap(a, "gn", d)
    check(f"{a} {d}: gap none", m0, gn_[0]); check(f"{a} {d}: SD none", s0, gn_[1])
    check(f"{a} {d}: gap BN", mb, gb[0]); check(f"{a} {d}: SD BN", sb, gb[1])
    check(f"{a} {d}: gap GN", mg, gg[0]); check(f"{a} {d}: SD GN", sg, gg[1])
    check(f"{a} {d}: % removed by BN", pct(1 - mb / m0), rb, 0); check(f"{a} {d}: % removed by GN", pct(1 - mg / m0), rg, 0)

# ---------------------------------------------------------------- Table 3
print("\nTable 3: GroupNorm group sizes and LayerNorm, 3 seeds (results/03_norm_mechanism)")
M = load("03_norm_mechanism", "results_mech.json")["A"]
mean = lambda x: float(np.mean(x))
T3 = {"CNN": {"none": (.137, None), "bn": (.033, .123), "gn4": (.104, .019), "gn8": (.106, .022), "gn16": (.094, .022), "ln": (.111, .010)},
      "ResCNN": {"none": (.267, None), "bn": (.128, .237), "gn4": (.254, .065), "gn8": (.269, .069), "gn16": (.259, .073), "ln": (.283, .053)}}
for a, rows in T3.items():
    base = mean(M[f"{a}-none-cifar100"]["test_adam"])
    for n, (g, ga) in rows.items():
        r = M[f"{a}-{n}-cifar100"]
        check(f"{a} {n}: gap", mean(r["test_muon"]) - mean(r["test_adam"]), g)
        if ga is not None: check(f"{a} {n}: AdamW gain", mean(r["test_adam"]) - base, ga)

# ---------------------------------------------------------------- Table 4
print("\nTable 4 / Figure 3: BatchNorm decomposition, 3 seeds (results/04_bn_decomposition)")
B = load("04_bn_decomposition", "results_bnd.json")
T4 = {"CNN": {"none": (None, .121, .011), "bn": (.121, .045, .006), "bn_center": (.121, .028, .004), "bn_scale": (.001, .137, .011),
              "bn_detach": (-.094, .208, .003), "in": (.011, .033, .005), "gn8": (.021, .104, .003)},
      "ResCNN": {"none": (None, .318, .005), "bn": (.221, .129, .004), "bn_center": (.196, .130, .006), "bn_scale": (.109, .221, .005),
                 "bn_detach": (.030, .258, .003), "in": (.116, .127, .011), "gn8": (.067, .265, .004)}}
for a, rows in T4.items():
    base = mean(B[f"{a}-none-cifar100"]["test_adam"])
    for n, (ga, g, s) in rows.items():
        r = B[f"{a}-{n}-cifar100"]; x = np.array(r["test_muon"]) - np.array(r["test_adam"])
        if ga is not None: check(f"{a} {n}: AdamW gain", mean(r["test_adam"]) - base, ga)
        check(f"{a} {n}: gap", x.mean(), g); check(f"{a} {n}: SD", x.std(), s)

# ---------------------------------------------------------------- Table 5
print("\nTable 5 / Figure 4: mean-direction fractions (results/05_mean_direction)")
D = {(r["arch"], r["norm"]): r for r in load("05_mean_direction", "results_dd_final.json")["ROWS"]}
T5 = {("CNN", "none"): (.56, .39, .016, 11.7, 5.5), ("CNN", "bn"): (.15, .07, .011, 33.3, 9.0),
      ("CNN", "bn_center"): (.18, .11, .012, 35.0, 10.5), ("CNN", "bn_scale"): (.58, .31, .017, 10.2, 6.2),
      ("CNN", "bn_detach"): (.58, .60, .015, 4.8, 3.3), ("CNN", "gn8"): (.61, .40, .017, 11.0, 7.1),
      ("ResCNN", "none"): (.66, .27, .021, 3.8, 3.5), ("ResCNN", "bn"): (.08, .07, .012, 12.8, 5.3),
      ("ResCNN", "bn_center"): (.09, .04, .011, 14.7, 7.9), ("ResCNN", "bn_scale"): (.31, .23, .018, 9.1, 4.8),
      ("ResCNN", "bn_detach"): (.65, .58, .019, 4.0, 3.0), ("ResCNN", "gn8"): (.68, .32, .023, 5.6, 3.8)}
for (a, n), (g, ad, mu, nr, st) in T5.items():
    r = D[(a, n)]
    check(f"{a} {n}: gradient fraction", r["g_frac"], g, 2); check(f"{a} {n}: AdamW update fraction", r["upd_adam"], ad, 2)
    check(f"{a} {n}: Muon update fraction", r["upd_muon"], mu, 3); check(f"{a} {n}: nr(G)", r["nr"], nr, 1)
    check(f"{a} {n}: st(A), centered", r["st_cent"], st, 1)

# ---------------------------------------------------------------- Table 6
print("\nTable 6 / Figure 5: gradient interventions, 3 seeds (results/06_interventions)")
S = load("06_interventions", "results_proj_final.json")["SUM"]
T6 = {"CNN": {"adamw": (.319, .004, None), "adamw_gc": (.278, .084, -30), "adamw_kmean": (.351, .002, 24),
              "adamw_mu": (.358, .006, 29), "adamw_cin": (.180, .003, -103), "muon": (.453, .002, None)},
      "ResCNN": {"adamw": (.227, .006, None), "adamw_gc": (.281, .005, 18), "adamw_kmean": (.382, .005, 52),
                 "adamw_mu": (.260, .033, 11), "adamw_cin": (.016, None, None), "muon": (.524, .002, None)}}
for a, rows in T6.items():
    g0 = S[f"{a}-adamw"]["gap_to_muon"]
    for m, (acc, sd, closed) in rows.items():
        r = S[f"{a}-{m}"]; check(f"{a} {m}: accuracy", r["acc"], acc)
        if sd is not None: check(f"{a} {m}: SD", r["sd"], sd)
        if closed is not None: check(f"{a} {m}: % gap closed", pct(r["gain_over_adamw"] / g0), closed, 0)

# ---------------------------------------------------------------- Table 7
print("\nTable 7 / Figure 6: ResNet-18, 2 seeds (results/07_resnet18)")
R = load("07_resnet18", "results_rob_final.json"); SU, DB = R["SUM"], R["DB"]["final"]
medfrac = lambda k: float(np.median(DB[k]["runs"]["0"]["mean_frac"]))
T7 = {"cifar100-none": (.607, .657, .739, .132, .173, .035, .006), "cifar100-bn": (.739, .741, .766, .027, .017, .004, .005),
      "cifar10-none": (.905, .912, .943, .038, .096, .035, .004), "cifar10-bn": (.933, .935, .944, .011, .013, .006, .004)}
for k, (a, d, m, g, fa, fd, fm) in T7.items():
    r = SU[k]
    check(f"{k}: AdamW", r["adamw"], a); check(f"{k}: AdamW + DCT", r["dct"], d); check(f"{k}: Muon", r["muon"], m)
    check(f"{k}: Muon - AdamW", r["gap"], g)
    check(f"{k}: update fraction AdamW", r["mf_adamw"], fa); check(f"{k}: update fraction DCT", medfrac(k + "-adamw_dct"), fd)
    check(f"{k}: update fraction Muon", r["mf_muon"], fm)

print(f"\n{n_ok} values match, {n_bad} mismatches.")
sys.exit(1 if n_bad else 0)
