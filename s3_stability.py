"""Test S3 clustering variants for stability under last-bit weight noise.

For each variant, Leiden runs on the recorded embedding's kNN graph, then on
copies whose connectivity weights carry relative noise of 1e-7 and 1e-6 (the
size of float32 rounding differences between platforms). A variant is portable
if the noisy runs give the same labels as the clean run.

The "rounded 1e-4" variants are what benchmark_tolerance.py version 1.3 and later
record (weight_decimals = 4).

Usage: python s3_stability.py RUN_DIR [--trials 20]
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scanpy as sc
from sklearn.metrics import adjusted_rand_score as ari

from s3_fingerprint import load_s3, neighbors

VARIANTS = {
    "current (n_iter=2)": dict(n_iterations=2, decimals=None),
    "converged (n_iter=-1)": dict(n_iterations=-1, decimals=None),
    "rounded 1e-4, n_iter=2": dict(n_iterations=2, decimals=4),
    "rounded 1e-4, n_iter=-1": dict(n_iterations=-1, decimals=4),
}


def run(adata, conn, n_iterations, decimals, seed=0):
    a = adata.copy()
    c = conn.copy()
    if decimals is not None:
        c.data = np.round(c.data.astype(np.float64), decimals)
        c.eliminate_zeros()
    a.obsp["connectivities"] = c
    sc.tl.leiden(a, resolution=1.0, random_state=seed, flavor="igraph",
                 n_iterations=n_iterations, directed=False)
    return a.obs["leiden"].astype(int).to_numpy()


def noisy(conn, rel, rng):
    c = conn.copy()
    c.data = c.data * (1.0 + rel * rng.standard_normal(c.data.shape))
    return ((c + c.T) / 2).tocsr()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    emb, rec, params = load_s3(args.run_dir)
    adata = neighbors(emb, n_neighbors=params["n_neighbors"], random_state=params["random_state"])
    conn = adata.obsp["connectivities"].tocsr()
    print(f"{'variant':26}{'flips@1e-7':>11}{'flips@1e-6':>11}{'min ARI':>9}"
          f"{'seed ARI range':>17}{'clusters':>9}")
    for name, v in VARIANTS.items():
        base = run(adata, conn, **v)
        out = []
        aris = []
        for rel in (1e-7, 1e-6):
            rng = np.random.default_rng(1)
            flips = 0
            for _ in range(args.trials):
                lab = run(adata, noisy(conn, rel, rng), **v)
                flips += int(not np.array_equal(lab, base))
                aris.append(ari(base, lab))
            out.append(f"{flips}/{args.trials}")
        seeds = [ari(base, run(adata, conn, seed=s, **v)) for s in range(1, 6)]
        print(f"{name:26}{out[0]:>11}{out[1]:>11}{min(aris):9.3f}"
              f"{min(seeds):8.3f}-{max(seeds):.3f}{len(np.unique(base)):>9}")


if __name__ == "__main__":
    main()
