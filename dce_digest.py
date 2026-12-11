"""Fast content digests for DCE (standard library only).

Hashes data in the form it already has in memory or on disk, without first
converting it to Python objects or JSON:

    digest_bytes(b)          bytes, bytearray, memoryview, array.array
    digest_array(a)          NumPy ndarray (dtype and shape are bound too)
    digest_sparse(m)         SciPy CSR/CSC matrix (data, indices, indptr, shape)
    digest_anndata(adata)    AnnData: X matrix plus cell and gene names
    digest_file(path)        any file, streamed in chunks (e.g. .h5ad, .pdb)
    combine(**parts)         one digest over several named digests

NumPy, SciPy and AnnData are never imported here; objects are recognised by
their attributes, so the module works with or without those packages.

Every digest starts with a small canonical-JSON header (kind, dtype, shape),
so two buffers with the same bytes but a different layout get different
digests.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

CHUNK = 8 * 1024 * 1024


def _header(h: "hashlib._Hash", **fields: Any) -> None:
    h.update(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\x00")


def _update_buffer(h: "hashlib._Hash", buf: Any) -> None:
    mv = memoryview(buf)
    if not mv.c_contiguous:
        raise ValueError("buffer must be C-contiguous; copy it first")
    h.update(mv.cast("B"))


def digest_bytes(buf: Any) -> str:
    h = hashlib.sha256()
    _header(h, kind="bytes", nbytes=memoryview(buf).nbytes)
    _update_buffer(h, buf)
    return h.hexdigest()


def _update_ndarray(h: "hashlib._Hash", a: Any, kind: str = "ndarray") -> None:
    if not a.flags["C_CONTIGUOUS"]:
        a = a.copy(order="C")
    _header(h, kind=kind, dtype=a.dtype.str, shape=list(a.shape))
    _update_buffer(h, a)


def digest_array(a: Any) -> str:
    h = hashlib.sha256()
    _update_ndarray(h, a)
    return h.hexdigest()


def _update_sparse(h: "hashlib._Hash", m: Any) -> None:
    fmt = m.format
    if fmt not in ("csr", "csc"):
        m = m.tocsr()
        fmt = "csr"
    if not m.has_canonical_format:
        m = m.copy()
        m.sum_duplicates()
        m.sort_indices()
    _header(h, kind="sparse", format=fmt, shape=list(m.shape))
    for part in (m.data, m.indices, m.indptr):
        _update_ndarray(h, part, kind="part")


def digest_sparse(m: Any) -> str:
    h = hashlib.sha256()
    _update_sparse(h, m)
    return h.hexdigest()


def _update_names(h: "hashlib._Hash", label: str, names: Iterable[str]) -> None:
    seq = names.tolist() if hasattr(names, "tolist") else list(names)
    blob = "\n".join(seq if all(type(x) is str for x in seq[:1]) else map(str, seq)).encode("utf-8")
    _header(h, kind="names", label=label, nbytes=len(blob))
    h.update(blob)


def digest_anndata(adata: Any) -> str:
    """Digest of an AnnData object's expression matrix and cell/gene identifiers."""
    h = hashlib.sha256()
    _header(h, kind="anndata", shape=list(adata.shape))
    x = adata.X
    if hasattr(x, "format") and hasattr(x, "indptr"):
        _update_sparse(h, x)
    else:
        _update_ndarray(h, x)
    _update_names(h, "obs_names", adata.obs_names)
    _update_names(h, "var_names", adata.var_names)
    return h.hexdigest()


def digest_file(path: str, chunk: int = CHUNK) -> str:
    """Streamed digest of a file's bytes; memory use stays at one chunk."""
    h = hashlib.sha256()
    _header(h, kind="file")
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def combine(**parts: str) -> str:
    """Single digest over named component digests (order-independent by name)."""
    h = hashlib.sha256()
    _header(h, kind="combined", parts=sorted(parts))
    h.update(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()
