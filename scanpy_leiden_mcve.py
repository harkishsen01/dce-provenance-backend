import numpy as np
import anndata as ad
import scanpy as sc
import scanpy._utils.random as R

print("long bits:", np.iinfo(np.dtype("long")).bits)
print("RandomState(0).tomaxint():", np.random.RandomState(0).tomaxint())

rng = np.random.default_rng(0)
centers = rng.normal(size=(4, 10))
adata = ad.AnnData(np.repeat(centers, 50, axis=0) + rng.normal(size=(200, 10)))
sc.pp.neighbors(adata, n_neighbors=10, use="X")

kw = dict(flavor="igraph", n_iterations=2, directed=False, random_state=0)
sc.tl.leiden(adata, out="obs.this_platform", **kw)


def windows_getrandbits(self, k):
    # what tomaxint() returns on Windows: one 32-bit Mersenne Twister draw, shifted
    rs = self._rng if isinstance(self._rng, np.random.RandomState) else self._rng.state
    return (int(rs._bit_generator.random_raw()) >> 1) & ((1 << k) - 1)


R._RNGIgraph.getrandbits = windows_getrandbits
sc.tl.leiden(adata, out="obs.windows", **kw)

a, b = adata.obs["this_platform"], adata.obs["windows"]
print("identical labels:", (a == b).all(), "| cells that differ:", int((a != b).sum()), "of", len(a))
