"""Separation margins: when can a tolerance tell honest numerical variance from a bug?

For the PCA step of the benchmark pipeline, this script compares each honest
back-end (a re-execution of the same algorithm with a different summation order,
library or precision) with each injected fault (a real change to the computation).

Scores, all against the recording (NumPy, one BLAS thread):
  S_emb  largest embedding column deviation as a fraction of its gap-scaled
         tolerance at the reference kappa (the "tol used" of benchmark_tolerance.py)
  S_var  largest relative eigenvalue deviation as a fraction of the 1e-4 bound

Margins for a fault f against a class C of honest back-ends (a policy must accept
every member of the class, so the class is represented by its worst case):
  M_gap = max(S_emb(f) / max_C S_emb, S_var(f) / max_C S_var)
          A policy of the recorded form (gap-scaled embedding rule plus a relative
          eigenvalue bound, each with its own scale) can accept all of C and reject
          f if and only if M_gap > 1 (ignoring the floor phi).
  M_any = max over embedding columns j of d_f(j) / max_C d(j), and over
          eigenvalues k of v_f(k) / max_C v(k), with d the largest absolute
          deviation in a column and v the absolute eigenvalue deviation. Honest
          deviations are floored at one unit roundoff of the value (u * |value|),
          since any single-precision re-execution may differ by that much.
          Any rule that thresholds each column and eigenvalue separately, of any
          shape, separates f from C only if M_any > 1. It is an upper bound that
          assumes the honest deviations were known in advance.

Faults are graded, so the output also gives, for each back-end class, the smallest
fault size that the recorded policy family could still detect.

Usage
  python separation_margin.py --out sep_results            # PBMC 3k + three synthetic sets
  python separation_margin.py --datasets pbmc --out sep_gpu  # e.g. on a Colab GPU
Back-ends using PyTorch are included when torch is installed (CUDA ones on a GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import types
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from benchmark_tolerance import PARAMS, POLICY, load_counts, make_pca, preprocess
from dce_tolerance import gap_tolerances

G = POLICY.rules["embedding"]["gap_scaled"]
VAR_REL = POLICY.rules["variance"]["rel"]
N = PARAMS["n_comps"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
DATASETS = {
    "pbmc": dict(h5ad=None, synthetic=False),
    "syn3k-s42": dict(h5ad=None, synthetic=True, cells=3000, seed=42),
    "syn3k-s43": dict(h5ad=None, synthetic=True, cells=3000, seed=43),
    "syn10k-s42": dict(h5ad=None, synthetic=True, cells=10000, seed=42),
}


def scaled_matrix(name, h5ad):
    spec = DATASETS[name]
    args = types.SimpleNamespace(synthetic=spec["synthetic"], h5ad=h5ad if name == "pbmc" else None,
                                 cells=spec.get("cells", 3000), genes=15000, seed=spec.get("seed", 42))
    x, mito, label = load_counts(args)
    out = preprocess({"data": x.data, "indices": x.indices, "indptr": x.indptr,
                      "shape": np.array(x.shape), "mito": mito},
                     **{k: PARAMS[k] for k in ("min_genes", "min_cells", "target_sum", "n_top_genes")})
    return out["x_scaled"].astype(np.float32), label


# ---------------------------------------------------------------------------
# Back-ends and faults
# ---------------------------------------------------------------------------
def honest_backends():
    names = ["numpy-mt", "numpy-chunked-64", "numpy-chunked-256", "numpy-chunked-1024"]
    try:
        import torch
        names.append("torch-cpu")
        if torch.cuda.is_available():
            names += ["torch-cuda", "torch-cuda-f64"]
    except ImportError:
        pass
    return names


CLASS = {"numpy-mt": "NumPy CPU", "numpy-chunked-64": "NumPy CPU", "numpy-chunked-256": "NumPy CPU",
         "numpy-chunked-1024": "NumPy CPU", "torch-cpu": "PyTorch CPU single",
         "torch-cuda": "PyTorch GPU single", "torch-cuda-f64": "PyTorch GPU double"}


def faulty(kind, size):
    """A PCA step with an injected change of the given size; same algorithm otherwise."""
    base = make_pca("numpy-1t")

    def run(x):
        x = x.copy()
        if kind == "cell-value":            # one stored value read wrongly (corruption)
            x[x.shape[0] // 2, x.shape[1] // 2] += np.float32(size)
        elif kind == "gene-scale":          # one gene scaled slightly (normalisation bug)
            x[:, x.shape[1] // 3] *= np.float32(1.0 + size)
        elif kind == "mean-offbyone":       # column means without the last cell
            return make_pca("fault-mean")({"x_scaled": x}, N)
        elif kind == "ddof":                # covariance divided by n instead of n-1
            return make_pca("fault-ddof")({"x_scaled": x}, N)
        return base({"x_scaled": x}, N)
    return run


FAULTS = ([("mean-offbyone", 1, "mean without last cell"), ("ddof", 1, "covariance / n")]
          + [("cell-value", s, f"one value +{s:g}") for s in (1e-3, 1e-2, 1e-1, 1.0)]
          + [("gene-scale", s, f"one gene x(1+{s:g})") for s in (1e-5, 1e-4, 1e-3, 1e-2)])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def scores(rec, out):
    tau = gap_tolerances(rec["variance"], G["kappa"], G["floor"], G["u"])
    col = np.abs(rec["embedding"].astype(np.float64) - out["embedding"].astype(np.float64)).max(axis=0)
    rel = np.abs(out["variance"].astype(np.float64) - rec["variance"]) / np.abs(rec["variance"].astype(np.float64))
    vdev = np.abs(out["variance"].astype(np.float64) - rec["variance"].astype(np.float64))
    return {"s_emb": float((col / tau).max()), "s_var": float(rel.max() / VAR_REL), "col": col, "vdev": vdev}


def ratio(a, b):
    if b == 0:
        return float("inf") if a > 0 else 0.0
    return a / b


def elementwise_ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.where(a > 0, np.inf, 0.0))


def margins(f, c):
    """f: fault scores; c: worst-case scores of an honest class."""
    m_gap = max(ratio(f["s_emb"], c["s_emb"]), ratio(f["s_var"], c["s_var"]))
    m_any = max(float(elementwise_ratio(f["col"], c["col"]).max()),
                float(elementwise_ratio(f["vdev"], c["vdev"]).max()))
    return m_gap, m_any


def worst_case(members, floors):
    return {"s_emb": max(m["s_emb"] for m in members), "s_var": max(m["s_var"] for m in members),
            "col": np.maximum(np.max([m["col"] for m in members], axis=0), floors["col"]),
            "vdev": np.maximum(np.max([m["vdev"] for m in members], axis=0), floors["vdev"])}


def run_dataset(name, h5ad):
    x, label = scaled_matrix(name, h5ad)
    rec = make_pca("numpy-1t")({"x_scaled": x}, N)
    lam = rec["variance"].astype(np.float64)
    floors = {"col": G["u"] * np.abs(rec["embedding"].astype(np.float64)).max(axis=0),
              "vdev": G["u"] * np.abs(lam)}
    out = {"dataset": label, "cells": int(x.shape[0]), "genes": int(x.shape[1]),
           "gap_over_lam1_min": float(np.min(np.abs(np.diff(lam))) / lam[0]),
           "backends": {}, "faults": {}, "margins": {}}
    b_sc = {}
    for b in honest_backends():
        t0 = time.time()
        b_sc[b] = scores(rec, make_pca(b)({"x_scaled": x}, N))
        out.setdefault("_arrays", {})[b] = {"col": b_sc[b]["col"].tolist(), "vdev": b_sc[b]["vdev"].tolist()}
        out["backends"][b] = {"s_emb": b_sc[b]["s_emb"], "s_var": b_sc[b]["s_var"],
                              "max_abs": float(b_sc[b]["col"].max()), "seconds": round(time.time() - t0, 1)}
    for kind, size, desc in FAULTS:
        f = scores(rec, faulty(kind, size)(x))
        key = f"{kind}:{size:g}"
        out["faults"][key] = {"desc": desc, "s_emb": f["s_emb"], "s_var": f["s_var"],
                              "max_abs": float(f["col"].max()),
                              "detected_at_kappa4": bool(f["s_emb"] > 1 or f["s_var"] > 1)}
        out["margins"][key] = {}
        for cls in dict.fromkeys(CLASS[b] for b in b_sc):
            c = worst_case([b_sc[b] for b in b_sc if CLASS[b] == cls], floors)
            m_gap, m_any = margins(f, c)
            out["margins"][key][cls] = {"gap": m_gap, "any": m_any}
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def fmt(m):
    return "inf" if m == float("inf") else (f"{m:.3g}" if m < 1000 else f"{m:.1e}")


def class_margin(res, key, cls, which):
    m = res["margins"][key].get(cls)
    return None if m is None else m[which]


def report(results):
    lines = [f"Separation margins (> 1 means a policy of the recorded form can accept the honest "
             f"back-end and reject the fault); machine {platform.machine()} {platform.system()}"]
    classes = []
    for r in results.values():
        for b in r["backends"]:
            if CLASS[b] not in classes:
                classes.append(CLASS[b])
    for name, r in results.items():
        lines.append(f"\n== {name}: {r['dataset']} ({r['cells']} cells x {r['genes']} genes); "
                     f"smallest relative eigengap {r['gap_over_lam1_min']:.1e}")
        lines.append("honest back-ends (scores at kappa=4; <= 1 passes): " + ", ".join(
            f"{b} emb {v['s_emb']:.2f} var {v['s_var']:.2f}" for b, v in r["backends"].items()))
        hdr = f"{'fault':26}{'S_emb':>9}{'S_var':>9}" + "".join(f"{c:>22}" for c in classes)
        lines.append(hdr)
        lines.append(" " * 44 + "".join(f"{'gap rule / any rule':>22}" for _ in classes))
        for key, f in r["faults"].items():
            cells = []
            for c in classes:
                g, k = class_margin(r, key, c, "gap"), class_margin(r, key, c, "any")
                cells.append(f"{'-' if g is None else fmt(g) + ' / ' + fmt(k):>22}")
            lines.append(f"{f['desc']:26}{f['s_emb']:9.3g}{f['s_var']:9.3g}" + "".join(cells))
    # Smallest detectable size per fault family and back-end class
    lines.append("\nSmallest fault size separable from every honest back-end of a class, "
                 "on every dataset (gap rule / any per-column rule):")
    for fam, sizes in (("cell-value", (1e-3, 1e-2, 1e-1, 1.0)), ("gene-scale", (1e-5, 1e-4, 1e-3, 1e-2))):
        for c in classes:
            cells = []
            for which in ("gap", "any"):
                worst = None
                for r in results.values():
                    ok = [s for s in sizes if (class_margin(r, f"{fam}:{s:g}", c, which) or 0) > 1]
                    smallest = min(ok) if ok else float("inf")
                    worst = smallest if worst is None else max(worst, smallest)
                cells.append("none" if worst == float("inf") else f"{worst:g}")
            lines.append(f"  {fam:12} {c:22} {cells[0]:>8} / {cells[1]}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--h5ad", default=None, help="local PBMC 3k file (else Scanpy downloads it)")
    ap.add_argument("--out", default="sep_results")
    ap.add_argument("--floor", type=float, default=None,
                    help="analysis only: score with this floor phi instead of the recorded one")
    args = ap.parse_args()
    if args.floor is not None:
        G["floor"] = args.floor
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for name in args.datasets:
        t0 = time.time()
        results[name] = run_dataset(name, args.h5ad)
        print(f"{name} done in {time.time() - t0:.0f} s", flush=True)
    text = report(results)
    print(text)
    meta = {"machine": platform.machine(), "system": platform.system(),
            "python": platform.python_version(), "backends": honest_backends()}
    with open(os.path.join(args.out, "separation.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1,
                  default=lambda o: None if o != o else ("inf" if o == float("inf") else o))
    with open(os.path.join(args.out, "separation.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
