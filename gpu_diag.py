"""Locate the source of the torch-cuda PCA deviation and size a GPU tolerance.

For each recorded run, S2 (PCA) is recomputed from its recorded input with the
covariance and the eigensolver placed on different back-ends and precisions.
Each result is scored like the benchmark: the largest column deviation as a
fraction of its gap-scaled tolerance at kappa = 4 ("tol used", <= 1 passes).

Needs PyTorch with a CUDA GPU (for example a Colab GPU runtime).

Usage: python gpu_diag.py RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from benchmark_tolerance import POLICY, _finish_pca, make_pca
from dce_runtime import DeterministicContextRuntime
from dce_tolerance import ObjectStore, gap_tolerances

G = POLICY.rules["embedding"]["gap_scaled"]
N_COMPS = 50


def load_s2(run_dir):
    rt = DeterministicContextRuntime(db_path=os.path.join(run_dir, "ledger.sqlite"))
    store = ObjectStore(os.path.join(run_dir, "objects"))
    node = rt.load_ledger()["s2_pca"]
    x = store.get_arrays(store.get_json(node.input_hash)["inputs"])["x_scaled"]
    rec = store.get_arrays(store.get_json(node.output_hash)["outputs"])
    rt.close()
    return x.astype(np.float32), rec


def hybrid(x, cov_on, cov_dtype, eig_on, eig_dtype):
    """Covariance on one back-end, eigendecomposition on another; projection in NumPy f32."""
    xc = x - x.mean(axis=0, dtype=np.float32)
    if cov_on == "numpy":
        xd = xc.astype(cov_dtype)
        cov = (xd.T @ xd) / cov_dtype(x.shape[0] - 1)
    else:
        t = torch.from_numpy(x).to("cuda", dtype=getattr(torch, np.dtype(cov_dtype).name))
        tc = t - t.mean(dim=0)
        cov = ((tc.T @ tc) / (x.shape[0] - 1)).cpu().numpy()
    cov = cov.astype(eig_dtype)
    if eig_on == "numpy":
        vecs, vals = _finish_pca(cov, np.linalg.eigh, N_COMPS, np.asarray)
    else:
        vecs, vals = _finish_pca(torch.from_numpy(cov).cuda(), torch.linalg.eigh, N_COMPS,
                                 lambda a: a.detach().cpu().numpy())
    return {"embedding": (xc @ vecs).astype(np.float32), "variance": vals}


def score(rec, out):
    tau = gap_tolerances(rec["variance"], G["kappa"], G["floor"], G["u"])
    dev = np.abs(rec["embedding"].astype(np.float64) - out["embedding"].astype(np.float64)).max(axis=0)
    ratio = dev / tau
    j = int(np.argmax(ratio))
    lam = rec["variance"].astype(np.float64)
    gaps = np.minimum(np.abs(np.diff(lam, prepend=np.inf)), np.abs(np.diff(lam, append=-np.inf)))
    rel_var = float(np.max(np.abs(out["variance"] - rec["variance"]) / np.abs(rec["variance"])))
    return float(ratio.max()), float(dev.max()), j, float(gaps[j] / lam[0]), rel_var, ratio


VARIANTS = [
    ("numpy-1t (recording config)", lambda x: make_pca("numpy-1t")({"x_scaled": x}, N_COMPS)),
    ("torch-cpu", lambda x: make_pca("torch-cpu")({"x_scaled": x}, N_COMPS)),
    ("torch-cuda", lambda x: make_pca("torch-cuda")({"x_scaled": x}, N_COMPS)),
    ("cov numpy f32 -> eigh cuda f32", lambda x: hybrid(x, "numpy", np.float32, "cuda", np.float32)),
    ("cov cuda f32 -> eigh numpy f32", lambda x: hybrid(x, "cuda", np.float32, "numpy", np.float32)),
    ("cov cuda f32 -> eigh cuda f64", lambda x: hybrid(x, "cuda", np.float32, "cuda", np.float64)),
    ("cov cuda f64 -> eigh cuda f64", lambda x: hybrid(x, "cuda", np.float64, "cuda", np.float64)),
    ("fault-mean (must diverge)", lambda x: make_pca("fault-mean")({"x_scaled": x}, N_COMPS)),
    ("fault-ddof (must diverge)", lambda x: make_pca("fault-ddof")({"x_scaled": x}, N_COMPS)),
]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found: gpu_diag.py compares GPU and CPU back-ends and needs one.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}; "
          f"TF32 matmul allowed: {torch.backends.cuda.matmul.allow_tf32}")
    for run in sys.argv[1:]:
        x, rec = load_s2(run)
        print(f"\n== {run}: {x.shape[0]} cells x {x.shape[1]} genes ==")
        print(f"{'variant':34}{'tol used':>9}{'max|dEmb|':>11}{'worst PC':>9}"
              f"{'gap/lam1':>10}{'rel dVar':>10}")
        results = {}
        for name, fn in VARIANTS:
            out = fn(x)
            s = score(rec, out)
            results[name] = s
            print(f"{name:34}{s[0]:9.2f}{s[1]:11.1e}{s[2] + 1:9d}{s[3]:10.1e}{s[4]:10.1e}")
        a = make_pca("torch-cuda")({"x_scaled": x}, N_COMPS)
        b = make_pca("torch-cuda")({"x_scaled": x}, N_COMPS)
        print(f"torch-cuda repeat bit-identical: {np.array_equal(a['embedding'], b['embedding'])}")
        r = results["torch-cuda"][5]
        top = np.argsort(r)[::-1][:5]
        print("torch-cuda worst PCs (tol used): " + ", ".join(f"PC{j + 1}={r[j]:.1f}" for j in top))
        print(f"torch-cuda PCs over tolerance: {int((r > 1).sum())} of {len(r)}")
        need = results["torch-cuda"][0] * G["kappa"]
        if need == 0:
            print("torch-cuda matched the recording exactly; no kappa change needed.")
            continue
        print(f"kappa that would pass torch-cuda here: {need:.1f}; at that kappa fault-mean scores "
              f"{results['fault-mean (must diverge)'][0] * G['kappa'] / need:.2f} and fault-ddof "
              f"{results['fault-ddof (must diverge)'][0] * G['kappa'] / need:.3f} (<= 1 means missed)")


if __name__ == "__main__":
    main()
