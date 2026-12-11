"""Cross-hardware replay experiment for DCE tolerance oracles.

Question: when the same single-cell pipeline is re-run on different hardware
or numerical back-ends, does DCE
  (a) keep lineage integrity bit-exact,
  (b) accept honest numerical variance within the declared tolerance, and
  (c) stop that variance from compounding, by replaying each step from its
      recorded inputs?

The pipeline is recorded as three DCE steps:
  S1 preprocess  QC, filtering, normalisation, log1p, 2,000 HVGs, scaling (Scanpy, CPU)
  S2 pca         50-component PCA in float32 (the hardware-sensitive step)
  S3 cluster     kNN graph + Leiden (CPU)

S2 is the same algorithm in every configuration (covariance by matrix product,
symmetric eigendecomposition, deterministic sign convention); only the
numerical back-end changes:
  numpy-1t        NumPy/BLAS, one thread (the recording configuration)
  numpy-mt        NumPy/BLAS, all threads
  numpy-chunked-N NumPy, covariance accumulated in blocks of N cells
                  (a different reduction order, as on a GPU); N=256 was used
                  to calibrate kappa, N=64 and N=1024 are held out
  torch-cpu       PyTorch on CPU                 (if torch is installed)
  torch-cuda      PyTorch on an NVIDIA GPU       (if CUDA is available)
  torch-cuda-f64  PyTorch on the GPU in float64, embedding rounded to
                  float32 (if CUDA is available)
  fault-ddof      injected change: covariance divided by n instead of n-1
  fault-mean      injected bug: column means computed without the last cell
The fault configurations must be reported as diverged.

S3 rounds the kNN edge weights to PARAMS["weight_decimals"] decimals before
Leiden, so last-bit differences in the weights cannot change the partition, and
(from version 1.4) gives igraph a random stream that is the same on every
platform. Scanpy's own bridge draws random bits with NumPy's tomaxint(), whose
range depends on the C long type (32-bit on Windows, 64-bit on Linux), so the
same seed gave different partitions on Windows and Linux.
The Python and package versions are committed in the envelope and every replay
lists those that differ from the recording.

Usage
-----
  python benchmark_tolerance.py all [--synthetic | --h5ad FILE]
      record with numpy-1t, then replay with every available configuration

  Across machines (the real cross-hardware test):
  python benchmark_tolerance.py record --out run1          # machine A
  (copy the run1 folder to machine B)
  python benchmark_tolerance.py replay --out run1 --config torch-cuda   # machine B

  Install the same package versions on both machines (requirements-lock.txt);
  the replay lists any that differ.

Requirements: scanpy, igraph, leidenalg (requirements-benchmark.txt);
torch optional.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import warnings

try:
    import numpy as np
    import scanpy as sc
    from threadpoolctl import threadpool_limits
except ImportError:
    sys.exit("Needs scanpy (with threadpoolctl): pip install -r requirements-benchmark.txt")

from dce_runtime import ContextEnvelope, DeterministicContextRuntime
from dce_tolerance import (ObjectStore, TolerancePolicy, bind_environment, bind_policy,
                           capture_environment, compare_outputs, gap_tolerances,
                           record_step, replay_step)

SCRIPT_VERSION = ("1.4 (environment pinned in envelope; Leiden edge weights rounded; "
                  "platform-independent Leiden random stream)")

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

PARAMS = {"min_genes": 200, "min_cells": 3, "target_sum": 1e4, "n_top_genes": 2000,
          "n_comps": 50, "n_neighbors": 15, "random_state": 0, "resolution": 1.0,
          "weight_decimals": 4, "leiden_rng": "portable"}

U_FLOAT32 = 2.0 ** -24          # unit roundoff of float32

# Policy recorded in the envelope (and therefore attested). kappa = 4 was set
# from the numpy-chunked-256 run on the calibration dataset (synthetic, seed 42);
# every other configuration and dataset is held out.
POLICY = TolerancePolicy({
    "embedding": {"gap_scaled": {"eigenvalues": "variance", "kappa": 4.0,
                                 "floor": 1e-4, "u": U_FLOAT32}},
    "variance": {"abs": 0.0, "rel": 1e-4},
    "labels": "exact",
})

# Analysis only (not recorded): the naive uniform rule declared before the
# first run, kept to show why a gap-aware rule is needed.
UNIFORM = TolerancePolicy({"embedding": {"abs": 1e-3, "rel": 0.0},
                           "variance": {"abs": 0.0, "rel": 1e-4}, "labels": "exact"})

CALIBRATION_DATASET = "synthetic seed 42"
ROLE = {"numpy-1t": "recording", "numpy-mt": "held-out", "numpy-chunked-256": "calibration",
        "numpy-chunked-64": "held-out", "numpy-chunked-1024": "held-out",
        "torch-cpu": "held-out", "torch-cuda": "held-out", "torch-cuda-f64": "held-out",
        "fault-ddof": "fault", "fault-mean": "fault"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_counts(args):
    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        n_cells, n_genes, n_types = args.cells, args.genes, 8
        base = rng.gamma(0.15, 0.5, n_genes)
        types = rng.integers(0, n_types, n_cells)
        markers = rng.random((n_types, n_genes)) < 0.03
        means = base[None, :] * np.where(markers, 6.0, 1.0)[types]
        depth = rng.lognormal(0.0, 0.4, n_cells)[:, None]
        counts = rng.poisson(depth * means).astype(np.float32)
        from scipy import sparse
        x = sparse.csr_matrix(counts)
        mito = np.arange(n_genes) < 13
        return x, mito, f"synthetic seed {args.seed} ({n_cells:,} cells, {n_types} cell types)"
    adata = sc.read_h5ad(args.h5ad) if args.h5ad else sc.datasets.pbmc3k()
    from scipy import sparse
    x = sparse.csr_matrix(adata.X).astype(np.float32)
    mito = np.asarray(adata.var_names.str.upper().str.startswith("MT-"), dtype=bool)
    return x, mito, (os.path.basename(args.h5ad) if args.h5ad else "10x PBMC 3k")


# ---------------------------------------------------------------------------
# Pipeline steps (inputs and outputs are dicts of arrays)
# ---------------------------------------------------------------------------
def preprocess(inp, min_genes, min_cells, target_sum, n_top_genes):
    import anndata as ad
    from scipy import sparse
    x = sparse.csr_matrix((inp["data"], inp["indices"], inp["indptr"]), shape=tuple(inp["shape"]))
    adata = ad.AnnData(X=x)
    adata.var["mt"] = inp["mito"]
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes)
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)
    return {"x_scaled": np.asarray(adata.X, dtype=np.float32),
            "cells": adata.obs_names.to_numpy().astype(np.int64),
            "genes": adata.var_names.to_numpy().astype(np.int64)}


def _finish_pca(cov, eigh, n_comps, to_numpy):
    vals, vecs = eigh(cov)                                   # ascending order
    if hasattr(vals, "flip"):                                # torch tensors
        vals, vecs = vals.flip(0), vecs.flip(1)
    else:
        vals, vecs = vals[::-1], vecs[:, ::-1]
    vecs = to_numpy(vecs[:, :n_comps])
    vals = to_numpy(vals[:n_comps])
    idx = np.abs(vecs).argmax(axis=0)                        # sign convention:
    signs = np.sign(vecs[idx, np.arange(vecs.shape[1])])     # largest loading positive
    signs[signs == 0] = 1
    return (vecs * signs).astype(np.float32), vals.astype(np.float32)


def make_pca(config):
    def numpy_pca(inp, n_comps):
        x = inp["x_scaled"].astype(np.float32)
        if config == "fault-mean":
            xc = x - x[:-1].mean(axis=0, dtype=np.float32)
        else:
            xc = x - x.mean(axis=0, dtype=np.float32)
        if config.startswith("numpy-chunked-"):
            block = int(config.rsplit("-", 1)[1])
            cov = np.zeros((xc.shape[1], xc.shape[1]), dtype=np.float32)
            for i in range(0, xc.shape[0], block):
                blk = xc[i:i + block]
                cov += blk.T @ blk
        else:
            cov = xc.T @ xc
        cov /= np.float32(xc.shape[0] if config == "fault-ddof" else xc.shape[0] - 1)
        vecs, vals = _finish_pca(cov, np.linalg.eigh, n_comps, np.asarray)
        return {"embedding": (xc @ vecs).astype(np.float32), "variance": vals}

    def torch_pca(inp, n_comps):
        import torch
        dev = "cuda" if config.startswith("torch-cuda") else "cpu"
        dtype = torch.float64 if config.endswith("-f64") else torch.float32
        x = torch.from_numpy(inp["x_scaled"].astype(np.float32)).to(dev, dtype=dtype)
        xc = x - x.mean(dim=0)
        cov = (xc.T @ xc) / (xc.shape[0] - 1)
        vecs, vals = _finish_pca(cov, torch.linalg.eigh, n_comps,
                                 lambda a: a.detach().cpu().numpy())
        emb = (xc @ torch.from_numpy(vecs).to(dev, dtype=dtype)).detach().cpu().numpy()
        return {"embedding": emb.astype(np.float32), "variance": vals}

    if config.startswith("torch"):
        return torch_pca

    def wrapped(inp, n_comps):
        limit = None if config == "numpy-mt" else 1
        with threadpool_limits(limits=limit):
            return numpy_pca(inp, n_comps)
    return wrapped


class PortableRNG:
    """Random source for igraph that yields the same stream on every platform
    (Python's Mersenne Twister). Replaces Scanpy's bridge, whose getrandbits()
    depends on the size of the C long type."""

    def __init__(self, seed):
        self._r = random.Random(seed)

    def getrandbits(self, k):
        return self._r.getrandbits(k)

    def randint(self, a, b):
        return self._r.randint(a, b)

    def random(self):
        return self._r.random()

    def gauss(self, mu, sigma):
        return self._r.gauss(mu, sigma)


def leiden_portable(conn, resolution, seed, n_iterations=2):
    """The igraph Leiden call that sc.tl.leiden(flavor="igraph") makes (same graph
    construction, objective and arguments), with PortableRNG as the random source."""
    import igraph as ig
    conn = conn.tocsr()
    sources, targets = conn.nonzero()
    g = ig.Graph(directed=False)
    g.add_vertices(conn.shape[0])
    g.add_edges(list(zip(sources.tolist(), targets.tolist())))
    g.es["weight"] = np.asarray(conn[sources, targets]).ravel()
    ig.set_random_number_generator(PortableRNG(seed))
    try:
        part = g.community_leiden(objective_function="modularity", weights="weight",
                                  resolution=resolution, n_iterations=n_iterations)
    finally:
        ig.set_random_number_generator(random)
    return np.asarray(part.membership, dtype=np.int64)


def cluster(inp, n_neighbors, random_state, resolution, weight_decimals=None,
            leiden_rng="scanpy"):
    import anndata as ad
    emb = inp["embedding"]
    adata = ad.AnnData(X=np.zeros((emb.shape[0], 1), dtype=np.float32))
    adata.obsm["X_pca"] = emb
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X_pca", random_state=random_state,
                    transformer="sklearn")   # exact kNN: no approximate search, no thread-count issues
    if weight_decimals is not None:
        # Round edge weights so last-bit differences between platforms (BLAS, libm,
        # numba/LLVM) cannot flip Leiden's choices. Measured with s3_stability.py.
        conn = adata.obsp["connectivities"].tocsr().astype(np.float64)
        conn.data = np.round(conn.data, weight_decimals)
        conn.eliminate_zeros()
        adata.obsp["connectivities"] = conn
    if leiden_rng == "portable":
        return {"labels": leiden_portable(adata.obsp["connectivities"], resolution, random_state)}
    # Recordings made before version 1.4 store no leiden_rng and replay this way.
    sc.tl.leiden(adata, resolution=resolution, random_state=random_state, flavor="igraph",
                 n_iterations=2, directed=False)
    return {"labels": adata.obs["leiden"].astype(int).to_numpy().astype(np.int64)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def available_configs():
    configs = ["numpy-1t", "numpy-mt", "numpy-chunked-256", "numpy-chunked-64",
               "numpy-chunked-1024"]
    try:
        import torch
        configs.append("torch-cpu")
        if torch.cuda.is_available():
            configs.append("torch-cuda")
            configs.append("torch-cuda-f64")
    except ImportError:
        pass
    return configs + ["fault-ddof", "fault-mean"]


def moved_fraction(a, b):
    """Share of cells whose cluster changed, after matching cluster IDs one-to-one
    (Leiden numbers clusters arbitrarily, so raw label comparison overstates change)."""
    from scipy.optimize import linear_sum_assignment
    ua, ai = np.unique(a, return_inverse=True)
    ub, bi = np.unique(b, return_inverse=True)
    table = np.zeros((len(ua), len(ub)), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    rows, cols = linear_sum_assignment(-table)
    return 1.0 - table[rows, cols].sum() / len(a)


def ari(a, b):
    """Adjusted Rand index (Hubert & Arabie), NumPy only."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    comb = lambda n: n * (n - 1) / 2.0
    s_ij = comb(table).sum()
    s_a, s_b = comb(table.sum(1)).sum(), comb(table.sum(0)).sum()
    expected = s_a * s_b / comb(len(a))
    max_idx = (s_a + s_b) / 2.0
    return 1.0 if max_idx == expected else float((s_ij - expected) / (max_idx - expected))


def envelope():
    env = ContextEnvelope("scanpy-pipeline-v1", "none", 0.0, PARAMS["random_state"], (),
                          {"pipeline": {"steps": ["preprocess", "pca", "cluster"]}})
    return bind_environment(bind_policy(env, POLICY), capture_environment())


def open_run(out):
    os.makedirs(out, exist_ok=True)
    return DeterministicContextRuntime(db_path=os.path.join(out, "ledger.sqlite")), \
        ObjectStore(os.path.join(out, "objects"))


# ---------------------------------------------------------------------------
# Record and replay
# ---------------------------------------------------------------------------
def record(args):
    if os.path.exists(os.path.join(args.out, "ledger.sqlite")):
        sys.exit(f"{args.out} already holds a recorded run; choose another --out")
    x, mito, label = load_counts(args)
    rt, store = open_run(args.out)
    env = envelope()
    s1 = record_step(rt, store, "s1_preprocess", [], env, "preprocess", preprocess,
                     {"data": x.data, "indices": x.indices, "indptr": x.indptr,
                      "shape": np.array(x.shape, dtype=np.int64), "mito": mito},
                     {k: PARAMS[k] for k in ("min_genes", "min_cells", "target_sum", "n_top_genes")})
    s2 = record_step(rt, store, "s2_pca", ["s1_preprocess"], env, "pca", make_pca(args.record_config),
                     {"x_scaled": s1["x_scaled"]}, {"n_comps": PARAMS["n_comps"]})
    record_step(rt, store, "s3_cluster", ["s2_pca"], env, "cluster", cluster,
                {"embedding": s2["embedding"]},
                {k: PARAMS[k] for k in ("n_neighbors", "random_state", "resolution", "weight_decimals",
                                         "leiden_rng")})
    meta = {"dataset": label, "cells": int(s1["x_scaled"].shape[0]),
            "genes": int(s1["x_scaled"].shape[1]), "record_config": args.record_config,
            "machine": platform.machine(), "python": platform.python_version(),
            "root": rt.ledger_merkle_root(), "chain_head": rt.verify_chain()}
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump(meta, f, indent=2)
    rt.close()
    print(f"Recorded {label}: {meta['cells']} cells x {meta['genes']} genes; root {meta['root'][:16]}...")
    return meta


def replay(args, config):
    rt, store = open_run(args.out)
    with open(os.path.join(args.out, "run.json")) as f:
        meta = json.load(f)
    integrity = rt.audit_ledger(meta["root"])
    r2 = replay_step(rt, store, "s2_pca", make_pca(config))
    r3_step = replay_step(rt, store, "s3_cluster", cluster)
    # End-to-end (what a naive re-run does): feed the replayed embedding forward.
    node2 = rt.load_ledger()["s2_pca"]
    x_scaled = store.get_arrays(store.get_json(node2.input_hash)["inputs"])
    new_out = make_pca(config)(x_scaled, PARAMS["n_comps"])
    new_emb = new_out["embedding"]
    rec_out = store.get_arrays(store.get_json(node2.output_hash)["outputs"])
    uni = compare_outputs(rec_out, new_out, UNIFORM)
    uni_verdict = ("bit-identical" if all(f.bit_identical for f in uni) else
                   "equivalent" if all(f.within_tolerance for f in uni) else "diverged")
    g = POLICY.rules["embedding"]["gap_scaled"]
    tau = gap_tolerances(rec_out["variance"], g["kappa"], g["floor"], g["u"])
    col_dev = np.abs(rec_out["embedding"].astype(np.float64) - new_emb.astype(np.float64)).max(axis=0)
    norm_dev = float(np.max(col_dev / tau)) if col_dev.shape == tau.shape else float("inf")
    rec_labels = store.get_arrays(store.get_json(rt.load_ledger()["s3_cluster"].output_hash)["outputs"])["labels"]
    step_labels = r3_step.replayed["labels"]
    e2e_labels = cluster({"embedding": new_emb},
                         **store.get_json(rt.load_ledger()["s3_cluster"].input_hash)["params"])["labels"]
    rt.close()
    emb = next(f for f in r2.fields if f.name == "embedding")
    var = next(f for f in r2.fields if f.name == "variance")
    role = ROLE.get(config, "held-out")
    if role == "calibration" and not meta["dataset"].startswith(CALIBRATION_DATASET):
        role = "held-out"
    return {"config": config, "role": role, "env": r2.environment, "uniform": uni_verdict,
            "norm_dev": norm_dev, "integrity": integrity, "pca_verdict": r2.verdict,
            "emb_bit": emb.bit_identical, "emb_max_abs": emb.max_abs, "emb_viol": emb.n_violations,
            "emb_n": emb.n_elements, "var_max_rel": var.max_rel,
            "cluster_stepwise": r3_step.verdict,
            "step_changed": float(moved_fraction(rec_labels, step_labels)),
            "step_ari": ari(rec_labels, step_labels),
            "e2e_changed": float(moved_fraction(rec_labels, e2e_labels)),
            "e2e_raw_changed": float(np.mean(e2e_labels != rec_labels)),
            "e2e_ari": ari(rec_labels, e2e_labels),
            "e2e_n_clusters": (int(len(np.unique(rec_labels))), int(len(np.unique(e2e_labels))))}


def print_table(meta, rows, latex):
    print(f"\nDataset: {meta['dataset']} ({meta['cells']} cells, {meta['genes']} genes); "
          f"recorded with {meta['record_config']} on {meta['machine']}, Python {meta['python']}")
    print(f"benchmark_tolerance.py version {SCRIPT_VERSION}")
    print(f"Recorded policy: {json.dumps(POLICY.to_dict())}")
    print("tol used = largest column deviation as a fraction of its gap-scaled "
          "tolerance (<= 1 passes)\n")
    hdr = (f"{'Replay config':19}{'role':12}{'ledger':8}{'S2 verdict':15}{'uniform rule':14}"
           f"{'max|dEmb|':>10}{'tol used':>10}{'rel dVar':>10}  {'S3 stepwise':20}{'S3 end-to-end':>38}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        nrec, nnew = r["e2e_n_clusters"]
        step = (r["cluster_stepwise"] if r["cluster_stepwise"] == "bit-identical" else
                f"{r['cluster_stepwise']} ({100*r['step_changed']:.2f}%)")
        e2e = (f"{100*r['e2e_changed']:.2f}% moved, ARI {r['e2e_ari']:.3f}, "
               f"{nrec}->{nnew} clusters")
        print(f"{r['config']:19}{r['role']:12}{'intact' if r['integrity'] else 'FAILED':8}"
              f"{r['pca_verdict']:15}{r['uniform']:14}{r['emb_max_abs']:10.1e}{r['norm_dev']:10.2f}"
              f"{r['var_max_rel']:10.1e}  {step:20}{e2e:>38}")
    env = rows[0]["env"] if rows else {}
    if any(r["cluster_stepwise"] != "bit-identical" for r in rows):
        print("\nS3 stepwise: Leiden re-run on the recorded embedding gave different labels "
              "(% = cells moved after matching cluster IDs).\nIf S2 is bit-identical too, the "
              "difference comes from this machine's S3 stage; compare stage fingerprints with "
              "s3_fingerprint.py.")
    if not env.get("pinned"):
        print("\nEnvironment: not pinned in this recording (made before version 1.3)")
    elif env.get("differences"):
        rec = env["recorded"]
        print(f"\nEnvironment differs from the recording ({rec['system']} {rec['machine']}):")
        for name, (was, now) in sorted(env["differences"].items()):
            print(f"  {name:14} recorded {was!s:16} replay {now}")
    else:
        print("\nEnvironment: Python and package versions match the recording")
    if latex:
        print("\n% LaTeX: config & role & S2 verdict & uniform rule & max|dEmb| & tol used & rel dVar & S3 stepwise & moved & ARI")
        for r in rows:
            step = r["cluster_stepwise"]
            if step != "bit-identical":
                step += f" ({100 * r['step_changed']:.2f}\\%)"
            print(f"\\texttt{{{r['config']}}} & {r['role']} & {r['pca_verdict']} & {r['uniform']} & "
                  f"{r['emb_max_abs']:.1e} & {r['norm_dev']:.2f} & {r['var_max_rel']:.1e} & "
                  f"{step} & {100*r['e2e_changed']:.2f}\\% & {r['e2e_ari']:.3f} \\\\")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["all", "record", "replay"])
    p.add_argument("--out", default="tolerance_run")
    p.add_argument("--h5ad")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--cells", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42, help="synthetic data seed (42 = calibration set)")
    p.add_argument("--genes", type=int, default=15000)
    p.add_argument("--record-config", default="numpy-1t")
    p.add_argument("--config", action="append", help="replay configuration(s); default: all available")
    p.add_argument("--latex", action="store_true")
    args = p.parse_args()

    if args.mode in ("all", "record"):
        record(args)
    if args.mode in ("all", "replay"):
        configs = args.config or available_configs()
        with open(os.path.join(args.out, "run.json")) as f:
            meta = json.load(f)
        rows = [replay(args, c) for c in configs]
        print_table(meta, rows, args.latex)


if __name__ == "__main__":
    main()
