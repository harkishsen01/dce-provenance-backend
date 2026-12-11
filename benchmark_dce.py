"""Benchmark harness for the DCE paper: fault injection (Q1, Table 3), cohort scale (Q2, worst case) and recursive context (Q3).

Standard library only (Python 3.10+). Run from the folder that holds
dce_runtime.py, dce_attest.py and dce_benchmark.py:

    python benchmark_dce.py

Prints LaTeX table rows. The overhead on a real
Scanpy pipeline (Q2, Table 4) comes from benchmark_realistic.py.

Measurement notes
-----------------
* Cohort scale (Q2): the cohort is content-addressed (SHA-256 over its packed bytes),
  and that hashing is counted as DCE overhead. The kernel is timed inside the
  tool call, so overhead = (digest + DCE step + Merkle root) - kernel, measured
  in the same run. Runtime construction (once per pipeline) is excluded.
* Recursive context (Q3): medians over repeated context assemblies; "turns kept" shows how
  many recent turns fit in the B_max budget.
* Fault injection (Q1): every fault scenario is an assertion; the script stops if any
  expected behaviour does not occur. Faults 5-7 escalate from a casual edit
  to a full, self-consistent rewrite of the ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
import time
from array import array

from dce_attest import HmacSha256Signer, attest, verify_attestation
from dce_benchmark import protac_cooperativity_score, scrna_quality_filter
from dce_runtime import (CHAIN_GENESIS, ContextEnvelope, DeterministicContextRuntime,
                         PolicyViolationError, chain_link)

B_MAX_CHARS = 8192
COHORT_RUNS = 20
WARMUP_RUNS = 2
CONTEXT_REPEATS = 200


def cohort_digest(cells: list[int]) -> str:
    """Content address of a cohort: SHA-256 over the packed per-cell counts."""
    return hashlib.sha256(array("I", cells).tobytes()).hexdigest()


def env(slices: tuple[str, ...], schemas: dict) -> ContextEnvelope:
    return ContextEnvelope(
        prompt_template="Execute reproducible scRNA-seq QC",
        model_id="deterministic-worker-v1",
        temperature=0.0,
        seed=42,
        context_slices=slices,
        tool_schemas=schemas,
    )


# ---------------------------------------------------------------------------
# Cohort scale (Q2, worst case)
# ---------------------------------------------------------------------------
def run_cohort_scale_benchmark(runs: int = COHORT_RUNS) -> None:
    scales = [("10^3", 1_000), ("10^4", 10_000), ("10^5", 100_000), ("10^6", 1_000_000)]
    rng = random.Random(42)
    base_env = env(("dataset=synthetic_cohort", "ref_genome=GRCh38"), {"scrna_qc": {"min_genes": "int"}})

    print("\n=== Q2 WORST CASE: COHORT SCALE (mean of %d runs; overhead mean +/- sd) ===" % runs)
    for exp_label, n_cells in scales:
        cohort = [rng.randint(50, 2500) for _ in range(n_cells)]
        kernels, overheads, totals = [], [], []

        for r in range(WARMUP_RUNS + runs):
            rt = DeterministicContextRuntime(max_context_chars=B_MAX_CHARS, db_path=":memory:")
            rt.register_policy(lambda t, a: a.get("min_genes", 200) >= 200 if t == "scrna_qc" else True)
            kernel_ms = [0.0]

            def timed_kernel(cohort_sha256: str, min_genes: int):
                k0 = time.perf_counter()
                out = scrna_quality_filter(cohort, min_genes)
                kernel_ms[0] = (time.perf_counter() - k0) * 1000
                return out

            t0 = time.perf_counter()
            digest = cohort_digest(cohort)
            rt.execute_step(
                step_id=f"step_qc_{r}",
                parent_ids=[],
                envelope=base_env,
                tool_name="scrna_qc",
                tool_fn=timed_kernel,
                tool_args={"cohort_sha256": digest, "min_genes": 200},
            )
            rt.compute_merkle_root()
            total_ms = (time.perf_counter() - t0) * 1000
            rt.close()

            if r >= WARMUP_RUNS:
                kernels.append(kernel_ms[0])
                totals.append(total_ms)
                overheads.append(total_ms - kernel_ms[0])

        k, o, t = statistics.mean(kernels), statistics.mean(overheads), statistics.mean(totals)
        sd = statistics.stdev(overheads)
        print(
            f"${exp_label}$ cells & ${k:,.2f}$ & ${o:,.2f} \\pm {sd:,.2f}$ & "
            f"${t:,.2f}$ & ${o / t * 100:,.2f}\\%$ \\\\"
        )


# ---------------------------------------------------------------------------
# Recursive context (Q3)
# ---------------------------------------------------------------------------
def _median_ms(fn, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def run_recursive_context_benchmark(repeats: int = CONTEXT_REPEATS) -> None:
    slice_payload = "step_telemetry_context_slice_" * 145   # about 4.2 KB per turn
    rt = DeterministicContextRuntime(max_context_chars=B_MAX_CHARS, db_path=":memory:")

    print("\n=== Q3: RECURSIVE CONTEXT (B_max = %d chars; median of %d) ===" % (B_MAX_CHARS, repeats))
    for turns in (10, 25, 50, 100):
        history = [f"turn_{i}:{slice_payload}" for i in range(turns)]

        def assemble_unpruned():
            blob = json.dumps(history)
            hashlib.sha256(blob.encode("utf-8")).hexdigest()
            return blob

        def assemble_pruned():
            blob = json.dumps(rt.prune_context(history))
            hashlib.sha256(blob.encode("utf-8")).hexdigest()
            return blob

        unpruned_kb = len(assemble_unpruned().encode("utf-8")) / 1024
        pruned_kb = len(assemble_pruned().encode("utf-8")) / 1024
        kept = len(rt.prune_context(history))
        u_ms = _median_ms(assemble_unpruned, repeats)
        p_ms = _median_ms(assemble_pruned, repeats)
        print(
            f"{turns} turns & ${unpruned_kb:,.1f}\\text{{ KB}}$ & ${pruned_kb:,.1f}\\text{{ KB}}$ & "
            f"{kept} & ${u_ms:,.3f}\\text{{ ms}}$ & ${p_ms:,.3f}\\text{{ ms}}$ \\\\"
        )
    rt.close()


# ---------------------------------------------------------------------------
# Fault injection (Q1)
# ---------------------------------------------------------------------------
def run_fault_injection_suite() -> None:
    print("\n=== Q1: FAULT-INJECTION VERIFICATION LOG ===")
    schemas = {"scrna_qc": {"min_genes": "int"}, "protac_score": {"linker_len": "int"}}
    base_env = env(("ref_genome=GRCh38",), schemas)

    # 1. Layer 4: policy blocks min_genes = 150 before execution
    rt1 = DeterministicContextRuntime(max_context_chars=B_MAX_CHARS)
    rt1.register_policy(lambda t, a: a.get("min_genes", 200) >= 200 if t == "scrna_qc" else True)
    ran = []
    try:
        rt1.execute_step("s1", [], base_env, "scrna_qc",
                         lambda cell_counts, min_genes: ran.append(1),
                         {"cell_counts": [450, 120, 890], "min_genes": 150})
        raise AssertionError("Fault 1: policy did not block min_genes=150")
    except PolicyViolationError:
        pass
    assert ran == [] and len(rt1.dag) == 0 and rt1.load_ledger() == {}
    print("[PASS] Fault 1 (min_genes=150): blocked by Layer 4; kernel not run; 0 DAG nodes written.")
    rt1.close()

    # 2. Layer 1: reference genome mismatch changes the envelope hash
    env37 = env(("ref_genome=GRCh37",), schemas)
    assert base_env.canonical_hash() != env37.canonical_hash()
    print("[PASS] Fault 2 (GRCh37 vs GRCh38): Layer 1 envelope hash diverged.")

    # 3. Layer 2: duplicate retry served from the idempotency cache
    rt3 = DeterministicContextRuntime(max_context_chars=B_MAX_CHARS)
    calls = {"n": 0}

    def counted_protac(linker_len, binding_affinity):
        calls["n"] += 1
        return protac_cooperativity_score(linker_len, binding_affinity)

    args = {"linker_len": 8, "binding_affinity": 0.92}
    rt3.execute_step("p1", [], base_env, "protac_score", counted_protac, args)
    hits = []
    for i in range(50):
        t0 = time.perf_counter()
        rt3.execute_step(f"p_retry_{i}", [], base_env, "protac_score", counted_protac, args)
        hits.append((time.perf_counter() - t0) * 1000)
    assert calls["n"] == 1
    print(f"[PASS] Fault 3 (duplicate retry x50): Layer 2 cache hit, median {statistics.median(hits):.3f} ms "
          f"(includes ledger write); 0 redundant kernel calls.")

    # 4. Layer 5: +1e-4 output drift fails the replay check
    clean = rt3.execute_step("p3", [], base_env, "protac_score", protac_cooperativity_score, args)
    drifted = {"cooperativity_index": round(clean["cooperativity_index"] + 0.0001, 4)}
    assert rt3.verify_replay("p3", clean) is True
    assert rt3.verify_replay("p3", drifted) is False
    print("[PASS] Fault 4 (+1e-4 drift): Layer 5 verify_replay() returned False.")
    rt3.close()

    # 5-7. Ledger tampering on an on-disk SQLite file, in escalating strength
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        rt5 = DeterministicContextRuntime(max_context_chars=B_MAX_CHARS, db_path=path)
        rt5.execute_step("s1", [], base_env, "protac_score", protac_cooperativity_score, args)
        rt5.execute_step("s2", ["s1"], base_env, "protac_score", protac_cooperativity_score,
                         {"linker_len": 10, "binding_affinity": 0.92})
        reference_root = rt5.compute_merkle_root()
        signer = HmacSha256Signer(os.urandom(32), key_id="bench-key")
        attestation = attest(rt5, signer)
        assert rt5.audit_ledger(reference_root) and verify_attestation(rt5, attestation, signer)

        # 5. Casual edit: refused by the append-only triggers
        try:
            with rt5.conn:
                rt5.conn.execute("UPDATE provenance_dag SET output_hash = ? WHERE step_id = 's1'", ("0" * 64,))
            raise AssertionError("Fault 5: append-only trigger did not refuse the UPDATE")
        except sqlite3.DatabaseError:
            pass
        assert rt5.audit_ledger(reference_root)
        print("[PASS] Fault 5 (SQLite row edit): refused by append-only trigger; ledger unchanged.")

        # 6. Attacker drops the triggers and edits a row
        with rt5.conn:
            rt5.conn.execute("DROP TRIGGER provenance_dag_no_update")
            rt5.conn.execute("DROP TRIGGER provenance_dag_no_delete")
            rt5.conn.execute("UPDATE provenance_dag SET output_hash = ? WHERE step_id = 's1'", ("0" * 64,))
        assert rt5.verify_chain() is None and rt5.audit_ledger(reference_root) is False
        print("[PASS] Fault 6 (trigger bypass + row edit): hash chain broken; audit_ledger() failed.")

        # 7. Attacker rewrites the ledger consistently and recomputes the root
        with rt5.conn:
            prev = CHAIN_GENESIS
            rows = rt5.conn.execute(
                "SELECT seq, step_id, parent_ids, envelope_hash, tool_name, input_hash,"
                " output_hash, policy_passed, latency_ms FROM provenance_dag ORDER BY seq").fetchall()
            for r in rows:
                node = DeterministicContextRuntime._row_node(r[1:] + (None, None))
                link = chain_link(prev, node.leaf_hash())
                rt5.conn.execute("UPDATE provenance_dag SET prev_chain_hash = ?, chain_hash = ? WHERE seq = ?",
                                 (prev, link, r[0]))
                prev = link
        forged_root = rt5.ledger_merkle_root()
        assert rt5.verify_chain() is not None and rt5.audit_ledger(forged_root)
        assert verify_attestation(rt5, attestation, signer) is False
        rt5.close()
    finally:
        os.remove(path)
    print("[PASS] Fault 7 (full rewrite with recomputed root): forgery self-consistent, "
          "but signed attestation failed.")


if __name__ == "__main__":
    print(f"Hardware: {platform.machine()} | OS: {platform.system()} {platform.release()} | "
          f"Python {sys.version.split()[0]}")
    run_cohort_scale_benchmark()
    run_recursive_context_benchmark()
    run_fault_injection_suite()
