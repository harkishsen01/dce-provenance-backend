"""Deterministic Context Engineering (DCE) reference runtime.

Zero-dependency (Python 3.10+ standard library only).

Layer 1  Bounded context pruning + canonical envelope hashing
Layer 2  Idempotent tool harness
Layer 3  Cryptographic execution lineage (append-only SQLite ledger)
Layer 4  Policy-as-Code guardrails, evaluated before any side effect
Layer 5  Merkle tree over all provenance vertices, inclusion proofs,
         deterministic replay checks and ledger audit
"""
from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

LEAF_PREFIX = b"\x00"   # domain separation (cf. RFC 6962)
NODE_PREFIX = b"\x01"


class PolicyViolationError(Exception):
    """Raised when Layer 4 Policy-as-Code blocks an unsafe state transition."""


class LineageError(Exception):
    """Raised when a step would break the DAG (duplicate id or unknown parent)."""


def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, no insignificant whitespace, no NaN/Infinity.

    Only JSON-native types are accepted, so every hash is reproducible across
    processes and machines (no repr()-based fallbacks).
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_obj(obj: Any) -> str:
    return sha256_hex(canonical_json(obj).encode("utf-8"))


@dataclass(frozen=True)
class ContextEnvelope:
    """Layer 1: immutable envelope binding prompt, model, sampling and schemas."""
    prompt_template: str
    model_id: str
    temperature: float
    seed: int
    context_slices: Tuple[str, ...]
    tool_schemas: Dict[str, Any]

    def canonical_hash(self) -> str:
        payload = asdict(self)
        payload["context_slices"] = list(self.context_slices)
        return hash_obj(payload)


@dataclass(frozen=True)
class ProvenanceNode:
    """Layer 3: one vertex of the execution DAG."""
    step_id: str
    parent_ids: Tuple[str, ...]
    envelope_hash: str
    tool_name: str
    input_hash: str
    output_hash: str
    policy_passed: bool
    latency_ms: float  # recorded for profiling; excluded from all hashes

    def leaf_record(self) -> Dict[str, Any]:
        """Deterministic fields committed to the Merkle tree."""
        return {
            "step_id": self.step_id,
            "parent_ids": sorted(self.parent_ids),
            "tool_name": self.tool_name,
            "envelope_hash": self.envelope_hash,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
        }

    def leaf_hash(self) -> bytes:
        return hashlib.sha256(
            LEAF_PREFIX + canonical_json(self.leaf_record()).encode("utf-8")
        ).digest()


# ---------------------------------------------------------------------------
# Layer 5: Merkle tree primitives
# ---------------------------------------------------------------------------
def _parent(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def merkle_root(leaves: List[bytes]) -> str:
    """Binary Merkle root. An unpaired node is promoted unchanged (never
    duplicated), so distinct leaf lists cannot share a root by padding."""
    if not leaves:
        return sha256_hex(b"")
    level = list(leaves)
    while len(level) > 1:
        nxt = [_parent(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0].hex()


def merkle_proof(leaves: List[bytes], index: int) -> List[Tuple[str, str]]:
    """Audit path for leaves[index]: list of (side, sibling_hex)."""
    proof: List[Tuple[str, str]] = []
    level = list(leaves)
    while len(level) > 1:
        sibling = index ^ 1
        if sibling < len(level):
            side = "L" if sibling < index else "R"
            proof.append((side, level[sibling].hex()))
        nxt = [_parent(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
        index //= 2
    return proof


def verify_merkle_proof(leaf: bytes, proof: List[Tuple[str, str]], root_hex: str) -> bool:
    node = leaf
    for side, sibling_hex in proof:
        sibling = bytes.fromhex(sibling_hex)
        node = _parent(sibling, node) if side == "L" else _parent(node, sibling)
    return node.hex() == root_hex


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
class DeterministicContextRuntime:
    """5-layer Deterministic Context Engineering (DCE) and provenance engine."""

    def __init__(self, max_context_chars: int = 8192, db_path: str = ":memory:"):
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive")
        self.max_context_chars = max_context_chars           # B_max, in characters
        self.dag: Dict[str, ProvenanceNode] = {}
        self.idempotency_cache: Dict[str, Any] = {}
        self.policies: List[Callable[[str, Dict[str, Any]], bool]] = []
        self.conn = sqlite3.connect(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS provenance_dag (
                    step_id       TEXT PRIMARY KEY,
                    parent_ids    TEXT NOT NULL,
                    envelope_hash TEXT NOT NULL,
                    tool_name     TEXT NOT NULL,
                    input_hash    TEXT NOT NULL,
                    output_hash   TEXT NOT NULL,
                    policy_passed INTEGER NOT NULL,
                    latency_ms    REAL NOT NULL
                )
                """
            )

    def close(self) -> None:
        self.conn.close()

    # --- Layer 4 -----------------------------------------------------------
    def register_policy(self, policy_fn: Callable[[str, Dict[str, Any]], bool]) -> None:
        self.policies.append(policy_fn)

    # --- Layer 1 -----------------------------------------------------------
    def prune_context(self, slices: List[str]) -> List[str]:
        """Pi(S, B_max): the longest contiguous suffix whose total length fits."""
        kept: List[str] = []
        used = 0
        for s in reversed(slices):
            if used + len(s) > self.max_context_chars:
                break                      # stop: keep the suffix contiguous
            kept.append(s)
            used += len(s)
        kept.reverse()
        return kept

    # --- Layers 1-4 --------------------------------------------------------
    def execute_step(
        self,
        step_id: str,
        parent_ids: List[str],
        envelope: ContextEnvelope,
        tool_name: str,
        tool_fn: Callable[..., Any],
        tool_args: Dict[str, Any],
    ) -> Any:
        t0 = time.perf_counter()

        if step_id in self.dag:
            raise LineageError(f"step_id '{step_id}' already recorded; ledger is append-only")
        missing = [p for p in parent_ids if p not in self.dag]
        if missing:
            raise LineageError(f"step '{step_id}' references unknown parents {missing}")

        # Layer 1
        bounded_env = ContextEnvelope(
            prompt_template=envelope.prompt_template,
            model_id=envelope.model_id,
            temperature=envelope.temperature,
            seed=envelope.seed,
            context_slices=tuple(self.prune_context(list(envelope.context_slices))),
            tool_schemas=envelope.tool_schemas,
        )
        env_hash = bounded_env.canonical_hash()
        in_hash = hash_obj(tool_args)
        idem_key = f"{env_hash}:{tool_name}:{in_hash}"

        # Layer 4 (before any execution, caching or ledger write)
        for policy in self.policies:
            if not policy(tool_name, tool_args):
                raise PolicyViolationError(
                    f"Blocked '{tool_name}' at step '{step_id}': invariant check failed."
                )

        # Layer 2
        if idem_key in self.idempotency_cache:
            result = copy.deepcopy(self.idempotency_cache[idem_key])
        else:
            result = tool_fn(**tool_args)
            self.idempotency_cache[idem_key] = copy.deepcopy(result)

        # Layer 3
        out_hash = hash_obj(result)
        node = ProvenanceNode(
            step_id=step_id,
            parent_ids=tuple(parent_ids),
            envelope_hash=env_hash,
            tool_name=tool_name,
            input_hash=in_hash,
            output_hash=out_hash,
            policy_passed=True,
            latency_ms=round((time.perf_counter() - t0) * 1000, 4),
        )
        with self.conn:
            self.conn.execute(
                "INSERT INTO provenance_dag VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (node.step_id, json.dumps(list(node.parent_ids)), node.envelope_hash,
                 node.tool_name, node.input_hash, node.output_hash,
                 int(node.policy_passed), node.latency_ms),
            )
        self.dag[step_id] = node
        return result

    # --- Layer 5 -----------------------------------------------------------
    def _sorted_nodes(self, nodes: Optional[Dict[str, ProvenanceNode]] = None) -> List[ProvenanceNode]:
        nodes = self.dag if nodes is None else nodes
        return [nodes[k] for k in sorted(nodes)]

    def compute_merkle_root(self) -> str:
        return merkle_root([n.leaf_hash() for n in self._sorted_nodes()])

    def inclusion_proof(self, step_id: str) -> List[Tuple[str, str]]:
        ordered = self._sorted_nodes()
        index = [n.step_id for n in ordered].index(step_id)
        return merkle_proof([n.leaf_hash() for n in ordered], index)

    def verify_replay(self, step_id: str, candidate_output: Any) -> bool:
        node = self.dag.get(step_id)
        return bool(node) and node.output_hash == hash_obj(candidate_output)

    def load_ledger(self) -> Dict[str, ProvenanceNode]:
        rows = self.conn.execute(
            "SELECT step_id, parent_ids, envelope_hash, tool_name, input_hash,"
            " output_hash, policy_passed, latency_ms FROM provenance_dag"
        ).fetchall()
        return {
            r[0]: ProvenanceNode(r[0], tuple(json.loads(r[1])), r[2], r[3], r[4],
                                 r[5], bool(r[6]), r[7])
            for r in rows
        }

    def audit_ledger(self, reference_root: str) -> bool:
        """Recompute the root from the persisted SQLite rows (not from memory)
        and compare it with a reference root held outside the ledger."""
        ledger = self.load_ledger()
        root = merkle_root([n.leaf_hash() for n in self._sorted_nodes(ledger)])
        return root == reference_root
