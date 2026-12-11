"""Realistic DCE overhead benchmark on a standard Scanpy preprocessing pipeline
(Q2 and Table 4 of the paper).

Answers one question: how much does full DCE lineage capture slow down a
real single-cell workflow?

Requirements (in addition to the DCE files):
    pip install scanpy            # optional for clustering: pip install igraph leidenalg

Usage:
    python benchmark_realistic.py                    # 10x PBMC 3k (downloaded once by Scanpy)
    python benchmark_realistic.py --h5ad cohort.h5ad # any AnnData file, e.g. from CELLxGENE
    python benchmark_realistic.py --synthetic        # offline smoke test with random counts
    python benchmark_realistic.py --pairs 30 --margin 1.0

Design
------
* Each pair runs the pipeline once without DCE (baseline) and once with DCE,
  in random order, on fresh copies of the same data, after warm-up pairs.
* The DCE run content-addresses the input (sparse matrix buffers plus cell and
  gene names), executes the pipeline as a DCE step, content-addresses the
  output, writes the ledger and computes the Merkle root. All of that except
  the pipeline itself counts as overhead.
* Two estimates are reported:
    - within-run overhead: DCE run total minus its own pipeline time;
    - paired wall-clock difference: DCE run total minus baseline total,
      which also captures indirect effects such as cache pollution.
* Uncertainty: bootstrap confidence intervals of the median (10,000 resamples).
* Verdict (one-sided test at 95%): the overhead is declared below the margin
  only if the upper end of the 90% bootstrap CI of the median within-run
  relative overhead (a one-sided 95% upper bound) is below the margin.
  The paired wall-clock difference is reported as a sanity check: its CI should
  include zero; it is too noisy on multi-threaded pipelines to carry the claim.
"""
from __future__ import annotations

import argparse
import platform
import random
import statistics
import sys
import time
import warnings

try:
    import numpy as np
    import scanpy as sc
except ImportError:
    sys.exit("This benchmark needs Scanpy (which also installs NumPy). Run:\n"
             "    py -3.12 -m pip install scanpy igraph leidenalg")

from dce_digest import combine, digest_anndata, digest_array, digest_sparse
from dce_runtime import ContextEnvelope, DeterministicContextRuntime

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

try:
    import igraph  # noqa: F401
    import leidenalg  # noqa: F401
    HAVE_LEIDEN = True
except ImportError:
    HAVE_LEIDEN = False

PARAMS = {"min_genes": 200, "min_cells": 3, "target_sum": 1e4, "n_top_genes": 2000,
          "n_pcs": 50, "n_neighbors": 15, "random_state": 0}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(args):
    if args.synthetic:
        import anndata as ad
        import pandas as pd
        from scipy import sparse
        rng = np.random.default_rng(42)
        n_cells, n_genes = args.cells, args.genes
        means = rng.gamma(0.15, 0.5, n_genes)          # about 7% non-zero, like 10x data
        depth = rng.lognormal(0.0, 0.4, n_cells)
        counts = rng.poisson(np.outer(depth, means)).astype(np.float32)
        genes = [f"MT-G{i}" if i < 13 else f"GENE{i}" for i in range(n_genes)]
        cells = [f"cell{i}" for i in range(n_cells)]
        adata = ad.AnnData(X=sparse.csr_matrix(counts), obs=pd.DataFrame(index=cells),
                           var=pd.DataFrame(index=genes))
        return adata, f"synthetic ({n_cells:,} cells)"
    if args.h5ad:
        return sc.read_h5ad(args.h5ad), args.h5ad
    return sc.datasets.pbmc3k(), "10x PBMC 3k"


# ---------------------------------------------------------------------------
# The pipeline being measured (standard Scanpy preprocessing)
# ---------------------------------------------------------------------------
def pipeline(adata):
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    sc.pp.filter_cells(adata, min_genes=PARAMS["min_genes"])
    sc.pp.filter_genes(adata, min_cells=PARAMS["min_cells"])
    sc.pp.normalize_total(adata, target_sum=PARAMS["target_sum"])
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=PARAMS["n_top_genes"])
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)
    n_pcs = min(PARAMS["n_pcs"], min(adata.shape) - 1)
    sc.tl.pca(adata, n_comps=n_pcs, random_state=PARAMS["random_state"])
    sc.pp.neighbors(adata, n_neighbors=PARAMS["n_neighbors"], n_pcs=n_pcs,
                    random_state=PARAMS["random_state"])
    if HAVE_LEIDEN:
        sc.tl.leiden(adata, random_state=PARAMS["random_state"], flavor="igraph",
                     n_iterations=2, directed=False)
    return adata


def result_digest(adata, full: bool) -> str:
    """Content address of the pipeline's results: PCA embedding, neighbour graph,
    HVG selection, retained cells and (if run) clusters. With full=True the
    entire processed expression matrix is bound as well."""
    parts = {
        "cells": digest_array(np.asarray(adata.obs_names, dtype=str)),
        "hvg_genes": digest_array(np.asarray(adata.var_names, dtype=str)),
        "pca": digest_array(np.ascontiguousarray(adata.obsm["X_pca"])),
        "connectivities": digest_sparse(adata.obsp["connectivities"]),
    }
    if "leiden" in adata.obs:
        parts["clusters"] = digest_array(adata.obs["leiden"].cat.codes.to_numpy())
    if full:
        parts["matrix"] = digest_anndata(adata)
    return combine(**parts)


def summary(adata) -> dict:
    out = {"n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars),
           "pca_var_ratio_top5": [round(float(v), 6) for v in adata.uns["pca"]["variance_ratio"][:5]]}
    if "leiden" in adata.obs:
        out["n_clusters"] = int(adata.obs["leiden"].nunique())
    return out


# ---------------------------------------------------------------------------
# One baseline run and one DCE run
# ---------------------------------------------------------------------------
ENVELOPE = ContextEnvelope(
    prompt_template="Standard Scanpy preprocessing",
    model_id="deterministic-worker-v1",
    temperature=0.0,
    seed=0,
    context_slices=("ref_genome=GRCh38",),
    tool_schemas={"scanpy_preprocess": {k: type(v).__name__ for k, v in PARAMS.items()}},
)


def run_baseline(raw) -> float:
    data = raw.copy()
    t0 = time.perf_counter()
    summary(pipeline(data))
    return (time.perf_counter() - t0) * 1000


def run_dce(raw, step: str, full_output: bool, cached_input: str | None = None) -> tuple[float, float, float]:
    """Returns (total_ms, pipeline_ms, digest_ms). With cached_input, the input
    digest computed once at load time is reused (data-catalogue scenario)."""
    data = raw.copy()
    rt = DeterministicContextRuntime(max_context_chars=8192, db_path=":memory:")
    times = {"pipeline": 0.0, "digest": 0.0}

    def tool(input_sha256: str, **params):
        k0 = time.perf_counter()
        result = pipeline(data)
        out = summary(result)
        times["pipeline"] = (time.perf_counter() - k0) * 1000
        d0 = time.perf_counter()
        out["output_sha256"] = result_digest(result, full_output)   # bind the results too
        times["digest"] += (time.perf_counter() - d0) * 1000
        return out

    t0 = time.perf_counter()
    d0 = time.perf_counter()
    input_digest = cached_input or digest_anndata(data)
    times["digest"] += (time.perf_counter() - d0) * 1000
    rt.execute_step(step, [], ENVELOPE, "scanpy_preprocess", tool,
                    {"input_sha256": input_digest, **PARAMS})
    rt.compute_merkle_root()
    total = (time.perf_counter() - t0) * 1000
    rt.close()
    return total, times["pipeline"], times["digest"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(values, level: float, resamples: int = 10_000, seed: int = 7):
    rng = random.Random(seed)
    n = len(values)
    meds = sorted(statistics.median(rng.choices(values, k=n)) for _ in range(resamples))
    lo = meds[int((1 - level) / 2 * resamples)]
    hi = meds[int((1 + level) / 2 * resamples) - 1]
    return lo, hi


def iqr(values):
    q = statistics.quantiles(values, n=4)
    return q[0], q[2]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", help="path to an AnnData .h5ad file")
    ap.add_argument("--synthetic", action="store_true", help="offline test with random counts")
    ap.add_argument("--cells", type=int, default=3000)
    ap.add_argument("--genes", type=int, default=15000)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--margin", type=float, default=1.0, help="overhead margin in percent")
    ap.add_argument("--hash-input-once", action="store_true",
                    help="hash the input once at load time and reuse it (data-catalogue scenario)")
    ap.add_argument("--full-output", action="store_true",
                    help="also hash the full processed expression matrix (slower, stricter)")
    args = ap.parse_args()

    raw, label = load_data(args)
    cached = digest_anndata(raw) if args.hash_input_once else None
    nnz = raw.X.nnz if hasattr(raw.X, "nnz") else int(np.count_nonzero(raw.X))
    print(f"Hardware: {platform.machine()} | OS: {platform.system()} {platform.release()} | "
          f"Python {sys.version.split()[0]} | Scanpy {sc.__version__}")
    print(f"Dataset: {label} | {raw.n_obs:,} cells x {raw.n_vars:,} genes | {nnz:,} non-zeros")
    print(f"Pipeline: QC, filter, normalise, log1p, HVG, scale, PCA, neighbours"
          f"{', Leiden' if HAVE_LEIDEN else ' (Leiden skipped: igraph/leidenalg not installed)'}")
    print(f"Input binding: {'hashed once at load time (catalogue)' if args.hash_input_once else 'hashed in every run'}")
    print(f"Output binding: {'results + full processed matrix' if args.full_output else 'results (PCA, graph, HVGs, cells, clusters)'}")
    print(f"Design: {args.warmup} warm-up + {args.pairs} paired runs, random order; margin {args.margin}%\n")

    order_rng = random.Random(2026)
    base, total, pipe, dig, rel_within, rel_paired = [], [], [], [], [], []
    for i in range(args.warmup + args.pairs):
        if order_rng.random() < 0.5:
            b = run_baseline(raw)
            t, p, d = run_dce(raw, f"run_{i}", args.full_output, cached)
        else:
            t, p, d = run_dce(raw, f"run_{i}", args.full_output, cached)
            b = run_baseline(raw)
        if i < args.warmup:
            continue
        base.append(b); total.append(t); pipe.append(p); dig.append(d)
        rel_within.append((t - p) / t * 100)
        rel_paired.append((t - b) / b * 100)
        print(f"  pair {i - args.warmup + 1:>2}: baseline {b:9.1f} ms | DCE {t:9.1f} ms "
              f"(pipeline {p:9.1f}, digests {d:6.2f}) | paired diff {rel_paired[-1]:+6.2f}%")

    over = [t - p for t, p in zip(total, pipe)]
    w95 = bootstrap_ci(rel_within, 0.95)
    p95 = bootstrap_ci(rel_paired, 0.95)
    w90 = bootstrap_ci(rel_within, 0.90)          # upper end = one-sided 95% bound
    below_margin = w90[1] < args.margin
    sd_base = statistics.stdev(base) / statistics.median(base) * 100

    print("\n=== RESULTS ===")
    print(f"Baseline pipeline (median): {statistics.median(base):,.1f} ms  "
          f"(run-to-run SD {sd_base:.2f}% of median)")
    print(f"DCE overhead within run (median): {statistics.median(over):.2f} ms "
          f"[IQR {iqr(over)[0]:.2f}-{iqr(over)[1]:.2f}], of which digests {statistics.median(dig):.2f} ms")
    print(f"Relative overhead within run: median {statistics.median(rel_within):.3f}% "
          f"(95% CI {w95[0]:.3f} to {w95[1]:.3f}%)")
    print(f"Paired wall-clock difference: median {statistics.median(rel_paired):+.3f}% "
          f"(95% CI {p95[0]:+.3f} to {p95[1]:+.3f}%) -- sanity check for indirect effects")
    verdict = (f"YES: overhead < {args.margin}% with 95% confidence (upper bound {w90[1]:.3f}%)"
               if below_margin else f"NO: upper 95% bound {w90[1]:.3f}% is not below {args.margin}%")
    print(f"Overhead below margin (one-sided 95%): {verdict}")

    print("\n=== LATEX ROW (Dataset & Pipeline ms & Overhead ms & Overhead % [95% CI] & Paired % [95% CI] & < margin) ===")
    print(f"{label} & ${statistics.median(base):,.0f}$ & ${statistics.median(over):.2f}$ & "
          f"${statistics.median(rel_within):.3f}\\%$ [${w95[0]:.3f}$, ${w95[1]:.3f}$] & "
          f"${statistics.median(rel_paired):+.2f}\\%$ [${p95[0]:+.2f}$, ${p95[1]:+.2f}$] & "
          f"{'Yes' if below_margin else 'No'} ($<{args.margin:g}\\%$) \\\\")


if __name__ == "__main__":
    main()
