"""Stage-by-stage fingerprint of the S3 clustering step for cross-machine diagnosis.

S3 = exact kNN (sklearn) -> UMAP connectivities -> weights rounded (v1.3 recordings)
-> Leiden (igraph). When two machines give different labels from the same recorded
embedding, this script shows which stage first differs and how sensitive Leiden is
to tiny weight changes. The S3 parameters (including the rounding) are read from the
recording, so the fingerprint matches what benchmark_tolerance.py replays.

Run it on both machines against the SAME recorded folder, then compare.

Usage
  python s3_fingerprint.py RUN_DIR --out fp_<machine>.json [--probe]
  python s3_fingerprint.py --compare fp_windows.json fp_colab.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PACKAGES = ["numpy", "scipy", "scikit-learn", "scanpy", "anndata", "umap-learn",
            "pynndescent", "numba", "llvmlite", "igraph", "leidenalg", "threadpoolctl",
            "pandas", "torch"]
# Used only for recordings made before the S3 parameters were stored (none so far).
DEFAULT_PARAMS = {"n_neighbors": 15, "random_state": 0, "resolution": 1.0,
                  "weight_decimals": None, "leiden_rng": "scanpy"}


def versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def blas_info():
    from threadpoolctl import threadpool_info
    keys = ("user_api", "internal_api", "version", "threading_layer", "architecture")
    return [{k: i.get(k) for k in keys} for i in threadpool_info()]


def digest(a):
    import numpy as np
    a = np.ascontiguousarray(a)
    m = hashlib.sha256()
    m.update(str(a.dtype).encode() + str(a.shape).encode())
    m.update(a.tobytes())
    return m.hexdigest()[:16]


def load_s3(run_dir):
    """Recorded S3 input embedding, output labels and parameters."""
    from dce_runtime import DeterministicContextRuntime
    from dce_tolerance import ObjectStore
    rt = DeterministicContextRuntime(db_path=os.path.join(run_dir, "ledger.sqlite"))
    store = ObjectStore(os.path.join(run_dir, "objects"))
    node = rt.load_ledger()["s3_cluster"]
    args = store.get_json(node.input_hash)
    emb = store.get_arrays(args["inputs"])["embedding"]
    labels = store.get_arrays(store.get_json(node.output_hash)["outputs"])["labels"]
    rt.close()
    params = {**DEFAULT_PARAMS, **args.get("params", {})}
    return emb, labels, params


def neighbors(emb, threads=None, dtype=None, n_neighbors=15, random_state=0):
    import anndata as ad
    import numpy as np
    import scanpy as sc
    from threadpoolctl import threadpool_limits
    x = emb if dtype is None else emb.astype(dtype)
    adata = ad.AnnData(X=np.zeros((x.shape[0], 1), dtype=np.float32))
    adata.obsm["X_pca"] = x
    with threadpool_limits(limits=threads):
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X_pca",
                        random_state=random_state, transformer="sklearn")
    return adata


def rounded(conn, decimals):
    """Edge weights as S3 passes them to Leiden (same steps as benchmark_tolerance.cluster)."""
    import numpy as np
    c = conn.tocsr().astype(np.float64)
    if decimals is not None:
        c.data = np.round(c.data, decimals)
        c.eliminate_zeros()
    return c


def leiden(adata, params, conn=None, seed=None):
    import numpy as np
    import scanpy as sc
    a = adata.copy()
    a.obsp["connectivities"] = rounded(a.obsp["connectivities"] if conn is None else conn,
                                       params["weight_decimals"])
    if params.get("leiden_rng") == "portable":
        from benchmark_tolerance import leiden_portable
        return leiden_portable(a.obsp["connectivities"], params["resolution"],
                               params["random_state"] if seed is None else seed)
    sc.tl.leiden(a, resolution=params["resolution"],
                 random_state=params["random_state"] if seed is None else seed,
                 flavor="igraph", n_iterations=2, directed=False)
    return a.obs["leiden"].astype(int).to_numpy().astype(np.int64)


def sparse_digest(m):
    import numpy as np
    return (digest(np.concatenate([m.indptr, m.indices]).astype(np.int64))
            + ":" + digest(m.data))


def knn_sets(adata):
    d = adata.obsp["distances"].tocsr()
    return [frozenset(d.indices[d.indptr[i]:d.indptr[i + 1]]) for i in range(d.shape[0])]


def fingerprint(run_dir, probe):
    import numpy as np
    from sklearn.metrics import adjusted_rand_score as ari
    emb, rec, params = load_s3(run_dir)
    nn = {"n_neighbors": params["n_neighbors"], "random_state": params["random_state"]}
    a = neighbors(emb, **nn)
    d, c = a.obsp["distances"].tocsr(), a.obsp["connectivities"].tocsr()
    lab = leiden(a, params)
    out = {
        "machine": platform.machine(), "system": platform.system(),
        "python": platform.python_version(), "versions": versions(), "blas": blas_info(),
        "s3_params": params,
        "stages": {
            "input_embedding": digest(emb),
            "knn_indices": digest(np.concatenate([d.indptr, d.indices])),
            "knn_distances": digest(d.data),
            "connectivities": sparse_digest(c),
            "connectivities_rounded": sparse_digest(rounded(c, params["weight_decimals"])),
            "labels": digest(lab),
        },
        "recorded_labels": digest(rec),
        "matches_recorded_labels": bool(np.array_equal(lab, rec)),
        "ari_vs_recorded": float(ari(rec, lab)),
    }
    if probe:
        p = {}
        # 1. Thread count for the distance computation (BLAS).
        a1 = neighbors(emb, threads=1, **nn)
        p["knn_1thread_same_distances"] = digest(a1.obsp["distances"].tocsr().data) == out["stages"]["knn_distances"]
        # 2. Float64 distances: do any neighbour sets change? (near-ties)
        a64 = neighbors(emb, dtype=np.float64, **nn)
        s32, s64 = knn_sets(a), knn_sets(a64)
        p["knn_rows_changed_float64"] = int(sum(x != y for x, y in zip(s32, s64)))
        lab64 = leiden(a64, params)
        p["float64_knn_labels_ari_vs_float32"] = float(ari(lab, lab64))
        p["float64_knn_labels_match_recorded"] = bool(np.array_equal(lab64, rec))
        # 3. Perturb connectivity weights by ~1e-7 relative (float32 rounding size),
        #    before the rounding step, as a platform difference would.
        rng = np.random.default_rng(0)
        flips, aris = 0, []
        for _ in range(10):
            cp = c.copy()
            cp.data = cp.data * (1.0 + 1e-7 * rng.standard_normal(cp.data.shape))
            cp = ((cp + cp.T) / 2).tocsr()  # keep it symmetric
            lp = leiden(a, params, conn=cp)
            flips += int(not np.array_equal(lp, lab))
            aris.append(float(ari(lab, lp)))
        p["weight_1e-7_perturbations_changing_labels"] = f"{flips}/10"
        p["weight_1e-7_perturbation_min_ari"] = min(aris)
        # 4. Leiden seed sensitivity on the identical graph.
        seeds = {s: leiden(a, params, seed=s) for s in range(10)}
        p["seed_ari_vs_seed0"] = [round(float(ari(seeds[0], seeds[s])), 3) for s in range(10)]
        p["seed_ari_vs_recorded"] = [round(float(ari(rec, seeds[s])), 3) for s in range(10)]
        p["any_seed_reproduces_recorded"] = [s for s in range(10) if np.array_equal(seeds[s], rec)]
        out["probe"] = p
    return out


def compare(fa, fb):
    docs = []
    for f in (fa, fb):
        with open(f) as fh:
            docs.append(json.load(fh))
    a, b = docs
    if a.get("s3_params") != b.get("s3_params"):
        print("Warning: the two fingerprints used different S3 parameters "
              "(were they made from the same recorded folder?)\n")
    print(f"A: {a['system']} {a['machine']} Python {a['python']}")
    print(f"B: {b['system']} {b['machine']} Python {b['python']}\n")
    first = None
    for stage in a["stages"]:
        if stage not in b["stages"]:
            print(f"{stage:22} missing in B (older fingerprint)")
            continue
        same = a["stages"][stage] == b["stages"][stage]
        print(f"{stage:22} {'same' if same else 'DIFFERENT'}")
        if not same and first is None:
            first = stage
    print(f"\nFirst stage that differs: {first or 'none'}\n")
    print("Package versions that differ:")
    for p in PACKAGES:
        if a["versions"].get(p) != b["versions"].get(p):
            print(f"  {p:15} {a['versions'].get(p)!s:12} vs {b['versions'].get(p)}")
    print("\nBLAS A:", json.dumps(a["blas"]))
    print("BLAS B:", json.dumps(b["blas"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--out", default="s3_fingerprint.json")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if not args.run_dir:
        ap.error("give a recorded run folder, or --compare A.json B.json")
    fp = fingerprint(args.run_dir, args.probe)
    with open(args.out, "w") as f:
        json.dump(fp, f, indent=2)
    print(json.dumps(fp, indent=2))


if __name__ == "__main__":
    main()
