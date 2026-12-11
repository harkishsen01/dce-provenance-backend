"""Unit tests for the DCE reference runtime (standard library only).

Run with:  python -m unittest -v test_dce_runtime
"""
import sqlite3
import unittest

from dce_attest import HmacSha256Signer, attest, verify_attestation
from dce_runtime import (
    CHAIN_GENESIS, ContextEnvelope, DeterministicContextRuntime, LineageError,
    PolicyViolationError, chain_link, merkle_root, verify_merkle_proof,
)

try:
    import cryptography  # noqa: F401
    HAVE_CRYPTOGRAPHY = True
except ImportError:
    HAVE_CRYPTOGRAPHY = False


def make_env(slices=("ctx",), seed=42):
    return ContextEnvelope("p", "model-x", 0.0, seed, tuple(slices), {"t": {"type": "object"}})


def double(x):
    return {"y": x * 2}


def bypass_append_only(rt):
    """Simulate an attacker with raw file access: drop the append-only triggers."""
    with rt.conn:
        rt.conn.execute("DROP TRIGGER provenance_dag_no_update")
        rt.conn.execute("DROP TRIGGER provenance_dag_no_delete")


def forge_full_rewrite(rt, step_id, new_output_hash):
    """Attacker rewrites one output and recomputes every chain link so the
    ledger is internally consistent again. Returns the forged Merkle root."""
    bypass_append_only(rt)
    with rt.conn:
        rt.conn.execute("UPDATE provenance_dag SET output_hash = ? WHERE step_id = ?",
                        (new_output_hash, step_id))
        prev = CHAIN_GENESIS
        rows = rt.conn.execute(
            "SELECT seq, step_id, parent_ids, envelope_hash, tool_name, input_hash,"
            " output_hash, policy_passed, latency_ms FROM provenance_dag ORDER BY seq").fetchall()
        for r in rows:
            node = DeterministicContextRuntime._row_node(r[1:] + (None, None))
            link = chain_link(prev, node.leaf_hash())
            rt.conn.execute("UPDATE provenance_dag SET prev_chain_hash = ?, chain_hash = ? WHERE seq = ?",
                            (prev, link, r[0]))
            prev = link
    return rt.ledger_merkle_root()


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
        bypass_append_only(self.rt)
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET output_hash = ? WHERE step_id = 's2'", ("0" * 64,))
        self.assertFalse(self.rt.audit_ledger(self.root))

    def test_ledger_audit_detects_lineage_edge_mutation(self):
        bypass_append_only(self.rt)
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET parent_ids = '[]' WHERE step_id = 's3'")
        self.assertFalse(self.rt.audit_ledger(self.root))

    def test_latency_is_not_part_of_root(self):
        bypass_append_only(self.rt)
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET latency_ms = 999.0")
        self.assertTrue(self.rt.audit_ledger(self.root))

    def test_odd_leaf_is_promoted_not_duplicated(self):
        a, b, c = (bytes([i]) * 32 for i in (1, 2, 3))
        self.assertNotEqual(merkle_root([a, b, c]), merkle_root([a, b, c, c]))


class TestAppendOnlyChain(unittest.TestCase):
    def setUp(self):
        self.rt = DeterministicContextRuntime()
        for i, x in enumerate((1, 2, 3)):
            self.rt.execute_step(f"s{i+1}", [f"s{i}"] if i else [], make_env(), "t", double, {"x": x})

    def test_update_is_refused(self):
        with self.assertRaises(sqlite3.DatabaseError):
            with self.rt.conn:
                self.rt.conn.execute("UPDATE provenance_dag SET output_hash = 'x' WHERE step_id = 's2'")

    def test_delete_is_refused(self):
        with self.assertRaises(sqlite3.DatabaseError):
            with self.rt.conn:
                self.rt.conn.execute("DELETE FROM provenance_dag WHERE step_id = 's3'")

    def test_chain_verifies_and_matches_memory(self):
        self.assertEqual(self.rt.verify_chain(), self.rt.chain_head())

    def test_chain_detects_mutation_after_trigger_bypass(self):
        bypass_append_only(self.rt)
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET output_hash = ? WHERE step_id = 's1'", ("0" * 64,))
        self.assertIsNone(self.rt.verify_chain())

    def test_chain_detects_deleted_row(self):
        bypass_append_only(self.rt)
        with self.rt.conn:
            self.rt.conn.execute("DELETE FROM provenance_dag WHERE step_id = 's2'")
        self.assertIsNone(self.rt.verify_chain())


class TestSignedAttestation(unittest.TestCase):
    KEY = bytes(range(32))

    def setUp(self):
        self.rt = DeterministicContextRuntime()
        self.rt.execute_step("s1", [], make_env(), "t", double, {"x": 1})
        self.rt.execute_step("s2", ["s1"], make_env(), "t", double, {"x": 2})
        self.signer = HmacSha256Signer(self.KEY, key_id="lab-key-1")
        self.att = attest(self.rt, self.signer, issued_at="2026-11-26T07:00:00+00:00")

    def test_valid_attestation_verifies(self):
        self.assertEqual(self.att.merkle_root, self.rt.compute_merkle_root())
        self.assertTrue(verify_attestation(self.rt, self.att, self.signer))

    def test_forged_rewrite_passes_audit_but_fails_attestation(self):
        forged_root = forge_full_rewrite(self.rt, "s2", "0" * 64)
        self.assertIsNotNone(self.rt.verify_chain())            # forgery is internally consistent
        self.assertTrue(self.rt.audit_ledger(forged_root))      # and matches its own root
        self.assertFalse(verify_attestation(self.rt, self.att, self.signer))

    def test_wrong_key_cannot_verify(self):
        other = HmacSha256Signer(bytes(32), key_id="lab-key-1")
        self.assertFalse(verify_attestation(self.rt, self.att, other))

    def test_edited_attestation_fails(self):
        from dataclasses import replace
        self.assertFalse(verify_attestation(self.rt, replace(self.att, n_steps=3), self.signer))

    def test_refuses_to_attest_broken_chain(self):
        bypass_append_only(self.rt)
        with self.rt.conn:
            self.rt.conn.execute("UPDATE provenance_dag SET input_hash = ? WHERE step_id = 's1'", ("0" * 64,))
        with self.assertRaises(ValueError):
            attest(self.rt, self.signer)

    @unittest.skipUnless(HAVE_CRYPTOGRAPHY, "optional 'cryptography' package not installed")
    def test_ed25519_public_verification(self):
        from dce_attest import Ed25519Signer, Ed25519Verifier
        signer = Ed25519Signer.generate("lab-ed25519-1")
        att = attest(self.rt, signer)
        verifier = Ed25519Verifier(signer.public_key_bytes(), "lab-ed25519-1")
        self.assertTrue(verify_attestation(self.rt, att, verifier))
        forge_full_rewrite(self.rt, "s1", "f" * 64)
        self.assertFalse(verify_attestation(self.rt, att, verifier))


class TestDigests(unittest.TestCase):
    def test_bytes_and_array_module(self):
        from array import array
        from dce_digest import digest_bytes
        a = array("I", [1, 2, 3])
        self.assertEqual(digest_bytes(a), digest_bytes(a.tobytes()))
        self.assertNotEqual(digest_bytes(a), digest_bytes(array("I", [1, 2, 4])))

    def test_file_streaming_matches_across_chunk_sizes(self):
        import os, tempfile
        from dce_digest import digest_file
        fd, path = tempfile.mkstemp()
        os.write(fd, os.urandom(100_000)); os.close(fd)
        try:
            self.assertEqual(digest_file(path, chunk=1024), digest_file(path, chunk=65536))
        finally:
            os.remove(path)

    def test_combine_is_order_independent(self):
        from dce_digest import combine
        self.assertEqual(combine(a="1", b="2"), combine(b="2", a="1"))
        self.assertNotEqual(combine(a="1", b="2"), combine(a="2", b="1"))

    def test_numpy_layout_is_bound(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        from dce_digest import digest_array
        x = np.arange(6, dtype=np.int32)
        self.assertNotEqual(digest_array(x.reshape(2, 3)), digest_array(x.reshape(3, 2)))
        self.assertNotEqual(digest_array(x), digest_array(x.astype(np.int64)))
        self.assertEqual(digest_array(x.reshape(2, 3).T), digest_array(np.ascontiguousarray(x.reshape(2, 3).T)))

    def test_sparse_matches_after_canonicalisation(self):
        try:
            import numpy as np
            from scipy import sparse
        except ImportError:
            self.skipTest("scipy not installed")
        from dce_digest import digest_sparse
        dense = np.array([[0, 1.0, 0], [2.0, 0, 3.0]], dtype=np.float32)
        a = sparse.csr_matrix(dense)
        b = sparse.coo_matrix(dense)
        self.assertEqual(digest_sparse(a), digest_sparse(b))
        dense[1, 2] = 3.5
        self.assertNotEqual(digest_sparse(a), digest_sparse(sparse.csr_matrix(dense)))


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
