"""Canonical two-stage DCE reference benchmark (synthetic fixture).

Stage 1  scRNA-seq quality-control filter over five fixed per-cell gene counts.
Stage 2  Simplified PROTAC cooperativity index: binding_affinity / (0.15 * linker_len).

Both kernels are deliberately minimal, deterministic stand-ins used to exercise
the provenance runtime; they are not biological models.

Run:  python dce_benchmark.py
"""
from __future__ import annotations

from typing import Any, Dict, List

from dce_runtime import ContextEnvelope, DeterministicContextRuntime

REFERENCE_CELL_COUNTS = [450, 120, 890, 1200, 650]
MIN_GENES_POLICY = 200


def scrna_quality_filter(cell_counts: List[int], min_genes: int) -> Dict[str, Any]:
    retained = [c for c in cell_counts if c >= min_genes]
    return {
        "retained_cells": len(retained),
        "mean_genes": round(sum(retained) / max(len(retained), 1), 2),
    }


def protac_cooperativity_score(linker_len: int, binding_affinity: float) -> Dict[str, Any]:
    if linker_len <= 0:
        raise ValueError("linker_len must be positive")
    return {"cooperativity_index": round(binding_affinity / (linker_len * 0.15), 4)}


def min_genes_policy(tool: str, args: Dict[str, Any]) -> bool:
    """Layer 4 invariant: scRNA-seq QC must use min_genes >= 200."""
    if tool == "scrna_qc":
        return args.get("min_genes", MIN_GENES_POLICY) >= MIN_GENES_POLICY
    return True


def linker_policy(tool: str, args: Dict[str, Any]) -> bool:
    """Layer 4 invariant: PROTAC linker length must be positive."""
    if tool == "protac_score":
        return args.get("linker_len", 0) > 0
    return True


REFERENCE_ENVELOPE = ContextEnvelope(
    prompt_template="Execute reproducible scRNA-seq QC and downstream PROTAC scoring",
    model_id="deterministic-worker-v1",
    temperature=0.0,
    seed=42,
    context_slices=("dataset=pbmc_10k_v3", "ref_genome=GRCh38", "assay=spatial_visium"),
    tool_schemas={"scrna_qc": {"min_genes": "int"}, "protac_score": {"linker_len": "int"}},
)


def build_runtime(db_path: str = ":memory:") -> DeterministicContextRuntime:
    runtime = DeterministicContextRuntime(max_context_chars=8192, db_path=db_path)
    runtime.register_policy(min_genes_policy)
    runtime.register_policy(linker_policy)
    return runtime


def run_reference_benchmark(
    runtime: DeterministicContextRuntime,
    min_genes: int = 200,
    linker_len: int = 8,
    binding_affinity: float = 0.92,
) -> Dict[str, Any]:
    qc_out = runtime.execute_step(
        step_id="step_1_scrna_qc",
        parent_ids=[],
        envelope=REFERENCE_ENVELOPE,
        tool_name="scrna_qc",
        tool_fn=scrna_quality_filter,
        tool_args={"cell_counts": list(REFERENCE_CELL_COUNTS), "min_genes": min_genes},
    )
    protac_out = runtime.execute_step(
        step_id="step_2_protac_score",
        parent_ids=["step_1_scrna_qc"],
        envelope=REFERENCE_ENVELOPE,
        tool_name="protac_score",
        tool_fn=protac_cooperativity_score,
        tool_args={"linker_len": linker_len, "binding_affinity": binding_affinity},
    )
    return {"qc_output": qc_out, "protac_output": protac_out}


if __name__ == "__main__":
    rt = build_runtime()
    out = run_reference_benchmark(rt)
    root = rt.compute_merkle_root()
    print(f"Step 1 Output: {out['qc_output']}")
    print(f"Step 2 Output: {out['protac_output']}")
    print(f"Replay Verified: {rt.verify_replay('step_2_protac_score', out['protac_output'])}")
    print(f"Ledger Audit:    {rt.audit_ledger(root)}")
    print(f"Pipeline Merkle Root: {root}")
