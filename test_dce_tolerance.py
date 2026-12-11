"""Tests for tolerance-bounded replay (dce_tolerance.py). Requires NumPy."""
import json
import os
import tempfile
import unittest

try:
    import numpy as np
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

from dce_runtime import ContextEnvelope, DeterministicContextRuntime

if HAVE_NUMPY:
    from dce_tolerance import (ObjectStore, StoreIntegrityError, TolerancePolicy,
                               bind_policy, record_step, replay_step)


def make_env(policy=None):
    env = ContextEnvelope("p", "m", 0.0, 42, ("ctx",), {"tool": {"type": "object"}})
    return bind_policy(env, policy) if policy is not None else env


def embed(inputs, scale=1.0):
    x = inputs["x"]
    return {"embedding": x * scale, "labels": (x[:, 0] > 0).astype(np.int64)}


def noisy(rel):
    """Same computation, with a relative perturbation standing in for hardware variance."""
    def tool(inputs, scale=1.0):
        out = embed(inputs, scale)
        out["embedding"] = out["embedding"] * (1.0 + rel)
        return out
    return tool


@unittest.skipUnless(HAVE_NUMPY, "NumPy not installed")
class TestToleranceReplay(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.standard_normal((50, 4))
        self.policy = TolerancePolicy({"embedding": {"abs": 0.0, "rel": 1e-6}, "labels": "exact"})
        self.rt = DeterministicContextRuntime()
        self.store = ObjectStore()
        record_step(self.rt, self.store, "s1", [], make_env(self.policy), "embed", embed,
                    {"x": self.x}, {"scale": 2.0})

    def test_identical_rerun_is_bit_identical(self):
        r = replay_step(self.rt, self.store, "s1", embed)
        self.assertEqual(r.verdict, "bit-identical")

    def test_small_variance_is_equivalent_not_identical(self):
        r = replay_step(self.rt, self.store, "s1", noisy(1e-9))
        self.assertEqual(r.verdict, "equivalent")
        emb = next(f for f in r.fields if f.name == "embedding")
        self.assertFalse(emb.bit_identical)
        self.assertTrue(emb.within_tolerance)

    def test_large_variance_diverges(self):
        r = replay_step(self.rt, self.store, "s1", noisy(1e-4))
        self.assertEqual(r.verdict, "diverged")
        emb = next(f for f in r.fields if f.name == "embedding")
        self.assertGreater(emb.n_violations, 0)

    def test_exact_field_tolerates_nothing(self):
        def flip_label(inputs, scale=1.0):
            out = embed(inputs, scale)
            out["labels"] = out["labels"].copy()
            out["labels"][0] ^= 1
            return out
        r = replay_step(self.rt, self.store, "s1", flip_label)
        self.assertEqual(r.verdict, "diverged")

    def test_nan_and_shape_changes_diverge(self):
        def with_nan(inputs, scale=1.0):
            out = embed(inputs, scale)
            out["embedding"] = out["embedding"].copy()
            out["embedding"][0, 0] = np.nan
            return out

        def wrong_shape(inputs, scale=1.0):
            out = embed(inputs, scale)
            out["embedding"] = out["embedding"][:-1]
            return out
        self.assertEqual(replay_step(self.rt, self.store, "s1", with_nan).verdict, "diverged")
        self.assertEqual(replay_step(self.rt, self.store, "s1", wrong_shape).verdict, "diverged")

    def test_policy_is_bound_into_the_root(self):
        loose = TolerancePolicy({"embedding": {"abs": 0.0, "rel": 1e-2}, "labels": "exact"})
        rt2, store2 = DeterministicContextRuntime(), ObjectStore()
        record_step(rt2, store2, "s1", [], make_env(loose), "embed", embed,
                    {"x": self.x}, {"scale": 2.0})
        self.assertNotEqual(self.rt.compute_merkle_root(), rt2.compute_merkle_root())

    def test_loosening_policy_in_store_is_detected(self):
        node = self.rt.dag["s1"]
        doc = json.loads(self.store._json[node.envelope_hash])
        doc["tool_schemas"]["__dce_tolerance_policy__"]["embedding"]["rel"] = 1.0
        self.store._json[node.envelope_hash] = json.dumps(doc)
        with self.assertRaises(StoreIntegrityError):
            replay_step(self.rt, self.store, "s1", noisy(1e-4))

    def test_tampered_recorded_output_is_detected(self):
        out_key = self.store.get_json(self.rt.dag["s1"].output_hash)["outputs"]
        self.store._tamper_array(out_key, "embedding", 1e-3)
        with self.assertRaises(StoreIntegrityError):
            replay_step(self.rt, self.store, "s1", embed)

    def test_stepwise_replay_does_not_compound(self):
        def downstream(inputs):
            return {"total": np.array([inputs["embedding"].sum()])}
        out1 = self.store.get_arrays(self.store.get_json(self.rt.dag["s1"].output_hash)["outputs"])
        record_step(self.rt, self.store, "s2", ["s1"], make_env(self.policy), "sum", downstream,
                    {"embedding": out1["embedding"]})
        # Step 1 replays with variance, but step 2 is replayed from its recorded input.
        self.assertEqual(replay_step(self.rt, self.store, "s1", noisy(1e-9)).verdict, "equivalent")
        self.assertEqual(replay_step(self.rt, self.store, "s2", downstream).verdict, "bit-identical")

    def test_disk_store_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            rt, store = DeterministicContextRuntime(), ObjectStore(d)
            record_step(rt, store, "s1", [], make_env(self.policy), "embed", embed,
                        {"x": self.x}, {"scale": 2.0})
            self.assertEqual(replay_step(rt, store, "s1", embed).verdict, "bit-identical")
            self.assertTrue(any(f.endswith(".npz") for f in os.listdir(d)))
            rt.close()

    def test_unbound_policy_defaults_to_exact(self):
        rt, store = DeterministicContextRuntime(), ObjectStore()
        record_step(rt, store, "s1", [], make_env(), "embed", embed, {"x": self.x}, {"scale": 2.0})
        self.assertEqual(replay_step(rt, store, "s1", noisy(1e-12)).verdict, "diverged")

    def tearDown(self):
        self.rt.close()


@unittest.skipUnless(HAVE_NUMPY, "NumPy not installed")
class TestGapScaledTolerance(unittest.TestCase):
    """Columns with nearly equal eigenvalues may move more; well-separated ones may not."""

    def setUp(self):
        from dce_tolerance import compare_outputs, gap_tolerances
        self.compare, self.gap_tol = compare_outputs, gap_tolerances
        self.lam = np.array([10.0, 2.0, 1.999, 1.0], dtype=np.float32)  # columns 1,2 near-degenerate
        self.emb = np.random.default_rng(1).standard_normal((20, 4)).astype(np.float32)
        self.policy = TolerancePolicy({"embedding": {"gap_scaled": {
            "eigenvalues": "variance", "kappa": 1.0, "floor": 1e-6, "u": 1e-6}},
            "variance": {"abs": 0.0, "rel": 1e-4}})

    def _replay(self, col, delta):
        e = self.emb.copy()
        e[:, col] += delta
        return {"embedding": e, "variance": self.lam.copy()}

    def test_tolerance_grows_as_gap_shrinks(self):
        tau = self.gap_tol(self.lam, 1.0, 1e-6, 1e-6)
        self.assertGreater(tau[1], 100 * tau[0])

    def test_ill_conditioned_column_may_move(self):
        rec = {"embedding": self.emb, "variance": self.lam}
        res = self.compare(rec, self._replay(2, 5e-3), self.policy)
        self.assertTrue(all(f.within_tolerance for f in res))

    def test_well_conditioned_column_may_not(self):
        rec = {"embedding": self.emb, "variance": self.lam}
        res = self.compare(rec, self._replay(0, 5e-3), self.policy)
        self.assertFalse(next(f for f in res if f.name == "embedding").within_tolerance)

    def test_policy_serialises_and_rejects_negative_values(self):
        self.assertIn("gap_scaled", self.policy.to_dict()["embedding"])
        bad = TolerancePolicy({"embedding": {"gap_scaled": {
            "eigenvalues": "variance", "kappa": -1, "floor": 0, "u": 1e-6}}})
        with self.assertRaises(ValueError):
            bad.to_dict()


@unittest.skipUnless(HAVE_NUMPY, "NumPy not installed")
class TestEnvironmentPinning(unittest.TestCase):
    """Package versions are committed in the envelope and compared on replay."""

    def _record(self, environment):
        from dce_tolerance import bind_environment
        rt, store = DeterministicContextRuntime(), ObjectStore()
        env = make_env(TolerancePolicy({"embedding": {"abs": 0.0, "rel": 1e-6}, "labels": "exact"}))
        if environment is not None:
            env = bind_environment(env, environment)
        x = np.random.default_rng(0).standard_normal((20, 3))
        record_step(rt, store, "s1", [], env, "embed", embed, {"x": x}, {"scale": 2.0})
        return rt, store

    def test_environment_is_part_of_envelope_hash(self):
        from dce_tolerance import bind_environment, capture_environment
        base = make_env()
        self.assertNotEqual(base.canonical_hash(),
                            bind_environment(base, capture_environment()).canonical_hash())

    def test_matching_environment_has_no_differences(self):
        from dce_tolerance import capture_environment
        rt, store = self._record(capture_environment())
        rep = replay_step(rt, store, "s1", embed)
        self.assertTrue(rep.environment["pinned"])
        self.assertEqual(rep.environment["differences"], {})
        self.assertEqual(rep.verdict, "bit-identical")

    def test_version_drift_is_reported_and_strict_mode_fails(self):
        from dce_tolerance import capture_environment
        env = capture_environment()
        env["packages"]["numpy"] = "0.0.1"
        rt, store = self._record(env)
        rep = replay_step(rt, store, "s1", embed)
        self.assertEqual(rep.environment["differences"]["numpy"][0], "0.0.1")
        self.assertEqual(rep.verdict, "bit-identical")
        strict = replay_step(rt, store, "s1", embed, strict_environment=True)
        self.assertEqual(strict.verdict, "environment-mismatch")
        self.assertFalse(strict.ok)

    def test_unpinned_recording_is_flagged(self):
        rt, store = self._record(None)
        rep = replay_step(rt, store, "s1", embed)
        self.assertFalse(rep.environment["pinned"])
        self.assertEqual(rep.environment["differences"], {})


if __name__ == "__main__":
    unittest.main()
