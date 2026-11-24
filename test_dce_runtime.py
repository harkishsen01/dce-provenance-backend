"""Unit tests for the DCE reference runtime (standard library only).

Run with:  python -m unittest -v test_dce_runtime
"""
import unittest

from dce_runtime import (
    ContextEnvelope, DeterministicContextRuntime, LineageError,
    PolicyViolationError, merkle_root, verify_merkle_proof,
)


def make_env(slices=("ctx",), seed=42):
    return ContextEnvelope("p", "model-x", 0.0, seed, tuple(slices), {"t": {"type": "object"}})


def double(x):
    return {"y": x * 2}


class TestLayer1(unittest.TestCase):
    def test_pruning_keeps_contiguous_suffix_within_budget(self):
        rt = DeterministicContextRuntime(max_context_chars=10)
        self.assertEqual(rt.prune_context(["aaaa", "bbbbbbbbbbbb", "cc", "ddd"]), ["cc", "ddd"])

    def test_pruned_size_never_exceeds_budget(self):
        rt = DeterministicContextRuntime(max_context_chars=8192)
        slices = ["x" * 700] * 100
        self.assertLessEqual(sum(map(len, rt.prune_context(slices))), 8192)

    def test_envelope_hash_sensitive_to_seed(self):
        self.assertNotEqual(make_env(seed=1).canonical_hash(), make_env(seed=2).canonical_hash())


class TestLayer2(unittest.TestCase):
    def test_idempotent_retry_does_not_recompute(self):
        calls = []

        def tool(x):
            calls.append(x)
            return {"y": x}

        rt = DeterministicContextRuntime()
        rt.execute_step("s1", [], make_env(), "t", tool, {"x": 1})
        rt.execute_step("s2", [], make_env(), "t", tool, {"x": 1})
        self.assertEqual(calls, [1])


class TestLayer3(unittest.TestCase):
    def test_duplicate_step_id_rejected(self):
        rt = DeterministicContextRuntime()
        rt.execute_step("s1", [], make_env(), "t", double, {"x": 1})
        with self.assertRaises(LineageError):
            rt.execute_step("s1", [], make_env(), "t", double, {"x": 2})

    def test_unknown_parent_rejected(self):
        rt = DeterministicContextRuntime()
        with self.assertRaises(LineageError):
            rt.execute_step("s2", ["missing"], make_env(), "t", double, {"x": 1})


class TestLayer4(unittest.TestCase):
    def test_policy_blocks_before_execution_and_ledger_write(self):
        ran = []
        rt = DeterministicContextRuntime()
        rt.register_policy(lambda name, args: args.get("min_genes", 200) >= 200)
        with self.assertRaises(PolicyViolationError):
            rt.execute_step("s1", [], make_env(), "qc", lambda min_genes: ran.append(1), {"min_genes": 150})
        self.assertEqual(ran, [])
        self.assertEqual(rt.dag, {})
        self.assertEqual(rt.load_ledger(), {})


class TestLayer5(unittest.TestCase):
    def setUp(self):
        self.rt = DeterministicContextRuntime()
        self.rt.execute_step("s1", [], make_env(), "t", double, {"x": 1})
        self.rt.execute_step("s2", ["s1"], make_env(), "t", double, {"x": 2})
        self.rt.execute_step("s3", ["s2"], make_env(), "t", double, {"x": 3})
        self.root = self.rt.compute_merkle_root()

    def test_root_is_deterministic_across_runs(self):
        rt2 = DeterministicContextRuntime()
        rt2.execute_step("s1", [], make_env(), "t", double, {"x": 1})
        rt2.execute_step("s2", ["s1"], make_env(), "t", double, {"x": 2})
        rt2.execute_step("s3", ["s2"], make_env(), "t", double, {"x": 3})
        self.assertEqual(rt2.compute_merkle_root(), self.root)

    def test_inclusion_proofs_verify(self):
        for sid in ("s1", "s2", "s3"):
            proof = self.rt.inclusion_proof(sid)
            self.assertTrue(verify_merkle_proof(self.rt.dag[sid].leaf_hash(), proof, self.root))

    def test_replay_detects_output_drift(self):
        self.assertTrue(self.rt.verify_replay("s2", {"y": 4}))
        self.assertFalse(self.rt.verify_replay("s2", {"y": 4.0001}))

    def test_ledger_audit_detects_row_mutation(self):
        self.assertTrue(self.rt.audit_ledger(self.root))
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET output_hash = ? WHERE step_id = 's2'", ("0" * 64,))
        self.assertFalse(self.rt.audit_ledger(self.root))

    def test_ledger_audit_detects_lineage_edge_mutation(self):
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET parent_ids = '[]' WHERE step_id = 's3'")
        self.assertFalse(self.rt.audit_ledger(self.root))

    def test_latency_is_not_part_of_root(self):
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET latency_ms = 999.0")
        self.assertTrue(self.rt.audit_ledger(self.root))

    def test_odd_leaf_is_promoted_not_duplicated(self):
        a, b, c = (bytes([i]) * 32 for i in (1, 2, 3))
        self.assertNotEqual(merkle_root([a, b, c]), merkle_root([a, b, c, c]))


class TestReferenceBenchmark(unittest.TestCase):
    REFERENCE_ROOT = "154b10e9d14e450e55b2cee900d9ac876df9be6fa1735a211fbf8ca97c60c725"

    def test_reference_outputs_and_root(self):
        from dce_benchmark import build_runtime, run_reference_benchmark
        rt = build_runtime()
        out = run_reference_benchmark(rt)
        self.assertEqual(out["qc_output"], {"retained_cells": 4, "mean_genes": 797.5})
        self.assertEqual(out["protac_output"], {"cooperativity_index": 0.7667})
        self.assertEqual(rt.compute_merkle_root(), self.REFERENCE_ROOT)
        self.assertTrue(rt.audit_ledger(self.REFERENCE_ROOT))

    def test_reference_policy_blocks_low_min_genes(self):
        from dce_benchmark import build_runtime, run_reference_benchmark
        with self.assertRaises(PolicyViolationError):
            run_reference_benchmark(build_runtime(), min_genes=150)


if __name__ == "__main__":
    unittest.main()
