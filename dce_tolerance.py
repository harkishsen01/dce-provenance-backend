"""Tolerance-bounded replay for DCE (Section "Lineage integrity versus replay equivalence").

Separates two questions that output hashing alone conflates:

  * Lineage integrity  - is the ledger exactly what was recorded?  (bit-exact,
                         handled by dce_runtime: chain, Merkle root, attestation)
  * Replay equivalence - does a re-execution on other hardware agree with the
                         recorded result, within a declared tolerance?

Design
------
* A TolerancePolicy is stored inside the envelope's ``tool_schemas`` under
  ``POLICY_KEY``. It is therefore part of the envelope hash, the Merkle leaf and
  the root: loosening it after the fact is detected like any other edit.
* An ObjectStore keeps the actual inputs, outputs and envelope of each step,
  content-addressed by the *same* hashes the ledger records. Replay fetches
  everything through ledger hashes and re-verifies each object on load, so it
  cannot be fed substituted inputs, outputs or tolerances.
* Replay is stepwise: a step is re-run from its *recorded* inputs, so deviation
  is judged against that step's own policy and does not compound downstream.

Requires NumPy (the core runtime stays dependency-free).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

from dce_digest import combine, digest_array
from dce_runtime import ContextEnvelope, DeterministicContextRuntime, hash_obj

POLICY_KEY = "__dce_tolerance_policy__"
ENV_KEY = "__dce_environment__"
EXACT = "exact"


class StoreIntegrityError(Exception):
    """An object in the store does not match the hash it is filed under."""


# ---------------------------------------------------------------------------
# Tolerance policy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TolerancePolicy:
    """Per-field comparison rules. Unlisted fields are compared exactly.

    rules: field -> "exact"
                  | {"abs": a, "rel": r}
                  | {"gap_scaled": {"eigenvalues": name, "kappa": k, "floor": f, "u": u}}

    Element-wise rule: an element passes if |recorded - replayed| <= a + r * |recorded|.

    Gap-scaled rule (for eigenvector-derived outputs such as PCA embeddings):
    column j may deviate by tau_j = max(f, k * u * lambda_max / gap_j), where
    lambda are the *recorded* eigenvalues in field `name`, gap_j is the distance
    from lambda_j to its nearest neighbour and u is the unit roundoff. This is
    the first-order perturbation bound for eigenvectors (Davis-Kahan): columns
    with nearly equal eigenvalues are ill-conditioned and legitimately move more.
    The tolerances are computed from recorded, attested values, so they cannot
    be tuned after the fact.
    """
    rules: Mapping[str, Any] = field(default_factory=dict)

    def rule(self, name: str) -> Any:
        return self.rules.get(name, EXACT)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self.rules.items():
            if v == EXACT:
                out[k] = EXACT
            elif "gap_scaled" in v:
                g = v["gap_scaled"]
                vals = {"eigenvalues": str(g["eigenvalues"]), "kappa": float(g["kappa"]),
                        "floor": float(g["floor"]), "u": float(g["u"])}
                if min(vals["kappa"], vals["floor"], vals["u"]) < 0:
                    raise ValueError(f"negative tolerance for field '{k}'")
                out[k] = {"gap_scaled": vals}
            else:
                a, r = float(v.get("abs", 0.0)), float(v.get("rel", 0.0))
                if a < 0 or r < 0:
                    raise ValueError(f"negative tolerance for field '{k}'")
                out[k] = {"abs": a, "rel": r}
        return out

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "TolerancePolicy":
        return cls(dict(d or {}))


def bind_policy(envelope: ContextEnvelope, policy: TolerancePolicy) -> ContextEnvelope:
    """Return a copy of the envelope whose hash commits to the tolerance policy."""
    schemas = dict(envelope.tool_schemas)
    schemas[POLICY_KEY] = policy.to_dict()
    return ContextEnvelope(envelope.prompt_template, envelope.model_id, envelope.temperature,
                           envelope.seed, tuple(envelope.context_slices), schemas)


# ---------------------------------------------------------------------------
# Environment pinning
# ---------------------------------------------------------------------------
DEFAULT_PACKAGES = ("numpy", "scipy", "scikit-learn", "scanpy", "anndata", "umap-learn",
                    "pynndescent", "numba", "llvmlite", "igraph", "leidenalg", "torch")


def capture_environment(packages=DEFAULT_PACKAGES) -> Dict[str, Any]:
    """Interpreter, platform and package versions of the running process.
    Packages that are not installed are recorded as None."""
    import platform
    from importlib.metadata import PackageNotFoundError, version
    pkgs: Dict[str, Optional[str]] = {}
    for name in packages:
        try:
            pkgs[name] = version(name)
        except PackageNotFoundError:
            pkgs[name] = None
    return {"python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "packages": pkgs}


def bind_environment(envelope: ContextEnvelope, environment: Mapping[str, Any]) -> ContextEnvelope:
    """Return a copy of the envelope whose hash commits to the environment, so the
    recorded versions are attested with the root like the tolerance policy."""
    schemas = dict(envelope.tool_schemas)
    schemas[ENV_KEY] = json.loads(json.dumps(environment))
    return ContextEnvelope(envelope.prompt_template, envelope.model_id, envelope.temperature,
                           envelope.seed, tuple(envelope.context_slices), schemas)


def environment_diff(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> Dict[str, List[Any]]:
    """Python and package versions that differ: name -> [recorded, current].
    Operating system and CPU are not compared: cross-hardware replay is intended."""
    diff: Dict[str, List[Any]] = {}
    if recorded.get("python") != current.get("python"):
        diff["python"] = [recorded.get("python"), current.get("python")]
    rp, cp = recorded.get("packages", {}), current.get("packages", {})
    for name in sorted(set(rp) | set(cp)):
        if rp.get(name) != cp.get(name):
            diff[name] = [rp.get(name), cp.get(name)]
    return diff


# ---------------------------------------------------------------------------
# Content-addressed object store
# ---------------------------------------------------------------------------
def arrays_digest(arrays: Mapping[str, Any]) -> str:
    """One digest over named arrays (dtype, shape and bytes of each)."""
    return combine(**{k: digest_array(np.ascontiguousarray(np.asarray(v)))
                      for k, v in arrays.items()})


class ObjectStore:
    """Stores JSON documents under hash_obj(doc) and array bundles under
    arrays_digest(bundle). Every load re-hashes and refuses on mismatch.
    ``root=None`` keeps objects in memory; otherwise they are written to disk."""

    def __init__(self, root: Optional[str] = None):
        self.root = root
        self._json: Dict[str, str] = {}
        self._arrays: Dict[str, Dict[str, np.ndarray]] = {}
        if root:
            os.makedirs(root, exist_ok=True)

    # JSON documents ------------------------------------------------------
    def put_json(self, doc: Any) -> str:
        key = hash_obj(doc)
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if self.root:
            with open(os.path.join(self.root, key + ".json"), "w", encoding="utf-8") as f:
                f.write(text)
        else:
            self._json[key] = text
        return key

    def get_json(self, key: str) -> Any:
        if self.root:
            with open(os.path.join(self.root, key + ".json"), encoding="utf-8") as f:
                text = f.read()
        else:
            text = self._json[key]
        doc = json.loads(text)
        if hash_obj(doc) != key:
            raise StoreIntegrityError(f"JSON object {key[:12]}... does not match its hash")
        return doc

    # Array bundles -------------------------------------------------------
    def put_arrays(self, arrays: Mapping[str, Any]) -> str:
        bundle = {k: np.ascontiguousarray(np.asarray(v)) for k, v in arrays.items()}
        key = arrays_digest(bundle)
        if self.root:
            np.savez(os.path.join(self.root, key + ".npz"), **bundle)
        else:
            self._arrays[key] = {k: v.copy() for k, v in bundle.items()}
        return key

    def get_arrays(self, key: str) -> Dict[str, np.ndarray]:
        if self.root:
            with np.load(os.path.join(self.root, key + ".npz"), allow_pickle=False) as z:
                bundle = {k: z[k] for k in z.files}
        else:
            bundle = {k: v.copy() for k, v in self._arrays[key].items()}
        if arrays_digest(bundle) != key:
            raise StoreIntegrityError(f"array bundle {key[:12]}... does not match its hash")
        return bundle

    # Test hook: simulate an attacker editing a stored object in place ------
    def _tamper_array(self, key: str, name: str, delta: float) -> None:
        if self.root:
            path = os.path.join(self.root, key + ".npz")
            with np.load(path) as z:
                bundle = {k: z[k] for k in z.files}
            bundle[name] = bundle[name] + delta
            np.savez(path, **bundle)
        else:
            self._arrays[key][name] = self._arrays[key][name] + delta


# ---------------------------------------------------------------------------
# Recording a step whose inputs and outputs are arrays
# ---------------------------------------------------------------------------
ArrayTool = Callable[..., Mapping[str, Any]]


def record_step(rt: DeterministicContextRuntime, store: ObjectStore, step_id: str,
                parent_ids: List[str], envelope: ContextEnvelope, tool_name: str,
                tool_fn: ArrayTool, inputs: Mapping[str, Any],
                params: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
    """Run ``tool_fn(inputs, **params)`` as a DCE step and keep its inputs,
    outputs and bounded envelope in the store under the ledger's own hashes.

    The ledger records tool_args = {"inputs": <digest>, "params": params} and
    the output {"outputs": <digest>}; policies receive these tool_args."""
    params = dict(params or {})
    in_key = store.put_arrays(inputs)
    tool_args = {"inputs": in_key, "params": params}
    holder: Dict[str, Dict[str, np.ndarray]] = {}

    def _run(inputs: str, params: Dict[str, Any]) -> Dict[str, str]:
        out = {k: np.asarray(v) for k, v in tool_fn(store.get_arrays(inputs), **params).items()}
        holder["out"] = out
        return {"outputs": store.put_arrays(out)}

    result = rt.execute_step(step_id, parent_ids, envelope, tool_name, _run, tool_args)
    node = rt.dag[step_id]

    bounded = ContextEnvelope(envelope.prompt_template, envelope.model_id, envelope.temperature,
                              envelope.seed, tuple(rt.prune_context(list(envelope.context_slices))),
                              envelope.tool_schemas)
    env_doc = asdict(bounded)
    env_doc["context_slices"] = list(bounded.context_slices)
    for key, expected in ((store.put_json(env_doc), node.envelope_hash),
                          (store.put_json(tool_args), node.input_hash),
                          (store.put_json(result), node.output_hash)):
        assert key == expected, "store key does not match ledger hash"
    return holder.get("out") or store.get_arrays(result["outputs"])  # cache hit path


# ---------------------------------------------------------------------------
# Comparison and stepwise replay
# ---------------------------------------------------------------------------
@dataclass
class FieldResult:
    name: str
    rule: Any
    bit_identical: bool
    within_tolerance: bool
    max_abs: float
    max_rel: float
    n_elements: int
    n_violations: int


@dataclass
class ReplayReport:
    step_id: str
    verdict: str                      # "bit-identical" | "equivalent" | "diverged"
                                      # | "environment-mismatch" (strict mode only)
    fields: List[FieldResult]
    environment: Dict[str, Any] = field(default_factory=dict)
    replayed: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return self.verdict in ("bit-identical", "equivalent")


def gap_tolerances(eigenvalues: np.ndarray, kappa: float, floor: float, u: float) -> np.ndarray:
    """Per-column tolerance tau_j = max(floor, kappa * u * max|lambda| / gap_j)."""
    lam = np.asarray(eigenvalues, dtype=np.float64).ravel()
    if lam.size == 1:
        return np.array([floor])
    d = np.abs(np.diff(lam))
    gaps = np.minimum(np.r_[np.inf, d], np.r_[d, np.inf])
    with np.errstate(divide="ignore"):
        tau = kappa * u * np.abs(lam).max() / gaps
    return np.maximum(floor, tau)


def compare_outputs(recorded: Mapping[str, np.ndarray], replayed: Mapping[str, np.ndarray],
                    policy: TolerancePolicy) -> List[FieldResult]:
    if set(recorded) != set(replayed):
        missing = sorted(set(recorded) ^ set(replayed))
        return [FieldResult(f"<structure:{','.join(missing)}>", EXACT, False, False,
                            float("inf"), float("inf"), 0, 1)]
    results = []
    for name in sorted(recorded):
        a, b = np.asarray(recorded[name]), np.asarray(replayed[name])
        rule = policy.rule(name)
        if a.shape != b.shape or a.dtype != b.dtype:
            results.append(FieldResult(name, rule, False, False, float("inf"),
                                       float("inf"), int(a.size), int(a.size)))
            continue
        bit = a.tobytes() == b.tobytes()
        numeric = np.issubdtype(a.dtype, np.number) and a.size > 0
        if numeric:
            fa, fb = a.astype(np.float64), b.astype(np.float64)
            diff = np.abs(fa - fb)
            scale = np.abs(fa)
            max_abs = float(np.nanmax(diff)) if not np.isnan(diff).all() else float("inf")
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(scale > 0, diff / scale, np.where(diff > 0, np.inf, 0.0))
            max_rel = float(np.nanmax(rel)) if not np.isnan(rel).all() else float("inf")
        else:
            max_abs = max_rel = 0.0 if bit else float("inf")
        if rule == EXACT or not numeric:
            ok = bit
            viol = 0 if bit else max(1, int(np.count_nonzero(a != b)))
        elif "gap_scaled" in rule:
            g = rule["gap_scaled"]
            tau = gap_tolerances(recorded[g["eigenvalues"]], g["kappa"], g["floor"], g["u"])
            if a.ndim == 0 or a.shape[-1] != tau.size:
                ok, viol = False, int(a.size)
            else:
                viol = int(np.count_nonzero(~(diff <= tau)))       # broadcast over last axis
                ok = viol == 0
        else:
            bad = ~(diff <= rule["abs"] + rule["rel"] * scale)   # NaN counts as a violation
            viol = int(np.count_nonzero(bad))
            ok = viol == 0
        results.append(FieldResult(name, rule, bit, ok, max_abs, max_rel, int(a.size), viol))
    return results


def replay_step(rt: DeterministicContextRuntime, store: ObjectStore, step_id: str,
                tool_fn: ArrayTool, strict_environment: bool = False) -> ReplayReport:
    """Re-run one recorded step from its recorded inputs and judge the result
    against the tolerance policy committed in that step's envelope.

    If the recording pinned its environment (bind_environment), Python and
    package versions that differ are listed in report.environment; with
    strict_environment=True any difference makes the verdict
    "environment-mismatch". The replayed arrays are kept in report.replayed.

    Every object is fetched through a hash taken from the persisted ledger row
    and re-verified, so substituted inputs, outputs or policies raise
    StoreIntegrityError (or KeyError if absent) instead of passing silently."""
    node = rt.load_ledger()[step_id]
    env_doc = store.get_json(node.envelope_hash)
    policy = TolerancePolicy.from_dict(env_doc["tool_schemas"].get(POLICY_KEY))
    tool_args = store.get_json(node.input_hash)
    recorded = store.get_arrays(store.get_json(node.output_hash)["outputs"])
    replayed = {k: np.asarray(v) for k, v in
                tool_fn(store.get_arrays(tool_args["inputs"]), **tool_args["params"]).items()}
    fields = compare_outputs(recorded, replayed, policy)
    if all(f.bit_identical for f in fields):
        verdict = "bit-identical"
    elif all(f.within_tolerance for f in fields):
        verdict = "equivalent"
    else:
        verdict = "diverged"
    recorded_env = env_doc["tool_schemas"].get(ENV_KEY)
    env_info: Dict[str, Any] = {"pinned": recorded_env is not None, "differences": {}}
    if recorded_env is not None:
        current = capture_environment(tuple(recorded_env.get("packages", {})) or DEFAULT_PACKAGES)
        env_info["recorded"] = recorded_env
        env_info["differences"] = environment_diff(recorded_env, current)
    if strict_environment and env_info["differences"]:
        verdict = "environment-mismatch"
    return ReplayReport(step_id, verdict, fields, env_info, replayed)
