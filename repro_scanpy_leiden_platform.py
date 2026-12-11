"""Minimal reproduction: sc.tl.leiden(flavor="igraph") gives different clusters on
Windows and Linux for the same seed, because the random bits passed to igraph come
from numpy.random.RandomState.tomaxint(), whose range follows the C long type
(32-bit on Windows, 64-bit on Linux and macOS).

Runs on any platform. It clusters PBMC 3k twice: once with this platform's stream,
and once with the stream a platform with the other C long width would produce,
emulated from the same Mersenne Twister state. If the labels differ, the result of
sc.tl.leiden depends on the operating system.

Usage: python repro_scanpy_leiden_platform.py
"""
import platform
from importlib.metadata import version

import numpy as np
import scanpy as sc
import scanpy._utils.random as R

LONG_BITS = np.iinfo(np.dtype("long")).bits


def raw32(rs: np.random.RandomState) -> int:
    return int(rs._bit_generator.random_raw())


def other_platform_tomaxint(rs: np.random.RandomState) -> int:
    """tomaxint() as a platform with the other C long width would compute it."""
    if LONG_BITS == 64:          # emulate Windows: one 32-bit draw, shifted
        return raw32(rs) >> 1
    hi, lo = raw32(rs), raw32(rs)  # emulate Linux/macOS: two 32-bit draws
    return ((hi << 32) | lo) >> 1


def legacy_state(rng_wrapper) -> np.random.RandomState:
    """The RandomState behind Scanpy's igraph bridge (1.12 and 1.13 layouts)."""
    r = rng_wrapper._rng
    return r if isinstance(r, np.random.RandomState) else r.state


def patch_bridge():
    orig = R._RNGIgraph.getrandbits

    def getrandbits(self, k):
        return other_platform_tomaxint(legacy_state(self)) & ((1 << k) - 1)

    R._RNGIgraph.getrandbits = getrandbits
    return orig


def main():
    print(f"{platform.system()} {platform.machine()}, C long = {LONG_BITS} bits; "
          f"scanpy {version('scanpy')}, numpy {np.__version__}, igraph {version('igraph')}")
    adata = sc.datasets.pbmc3k()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=50, random_state=0)
    sc.pp.neighbors(adata, n_neighbors=15, random_state=0)

    kw = dict(flavor="igraph", n_iterations=2, directed=False, random_state=0)
    sc.tl.leiden(adata, key_added="this_platform", **kw)
    orig = patch_bridge()
    try:
        sc.tl.leiden(adata, key_added="other_platform", **kw)
    finally:
        R._RNGIgraph.getrandbits = orig

    a = adata.obs["this_platform"].to_numpy()
    b = adata.obs["other_platform"].to_numpy()
    from sklearn.metrics import adjusted_rand_score
    print(f"clusters: {len(set(a))} vs {len(set(b))}; identical labels: {np.array_equal(a, b)}; "
          f"ARI {adjusted_rand_score(a, b):.3f}")


if __name__ == "__main__":
    main()
