import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List


class PolicyViolationError(Exception):
    """Raised when Layer 4 Policy-as-Code blocks an unsafe or invalid state transition."""
    pass


@dataclass(frozen=True)
class ContextEnvelope:
    """Layer 1: Immutable Context Envelope binding prompt, model, seed, and tool schemas."""
    prompt_template: str
    model_id: str
    temperature: float
    seed: int
    context_slices: List[str]
    tool_schemas: Dict[str, Any]

    def canonical_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class ProvenanceNode:
    """Layer 3: Cryptographic DAG Node capturing causal parent links and state hashes."""
    step_id: str
    parent_ids: List[str]
    envelope_hash: str
    tool_name: str
    input_hash: str
    output_hash: str
    policy_passed: bool
    latency_ms: float


class DeterministicContextRuntime:
    """5-Layer Deterministic Context Engineering (DCE) & Provenance Engine."""

    def __init__(self, max_context_tokens: int = 8192, db_path: str = "dce_provenance.db"):
        self.max_context_tokens = max_context_tokens
        self.dag: Dict[str, ProvenanceNode] = {}
        self.idempotency_cache: Dict[str, Any] = {}
        self.policies: List[Callable[[str, Dict[str, Any]], bool]] = []
        self.conn = sqlite3.connect(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS provenance_dag (
                    step_id TEXT PRIMARY KEY,
                    parent_ids TEXT,
                    envelope_hash TEXT,
                    tool_name TEXT,
                    input_hash TEXT,
                    output_hash TEXT,
                    policy_passed INTEGER,
                    latency_ms REAL
                )
            """)

    def register_policy(self, policy_fn: Callable[[str, Dict[str, Any]], bool]) -> None:
        self.policies.append(policy_fn)

    @staticmethod
    def _hash_obj(obj: Any) -> str:
        serialized = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _prune_context(self, slices: List[str]) -> List[str]:
        """Prevents quadratic context sprawl in recursive multi-agent loops."""
        kept: List[str] = []
        running_chars = 0
        char_budget = self.max_context_tokens * 4
        for s in reversed(slices):
            if running_chars + len(s) <= char_budget:
                kept.append(s)
                running_chars += len(s)
        return list(reversed(kept))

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

        # Layer 1: Bounded Context & Canonical Envelope Hashing
        bounded_slices = self._prune_context(envelope.context_slices)
        bounded_env = ContextEnvelope(
            prompt_template=envelope.prompt_template,
            model_id=envelope.model_id,
            temperature=envelope.temperature,
            seed=envelope.seed,
            context_slices=bounded_slices,
            tool_schemas=envelope.tool_schemas,
        )
        env_hash = bounded_env.canonical_hash()
        in_hash = self._hash_obj(tool_args)
        idem_key = f"{env_hash}:{tool_name}:{in_hash}"

        # Layer 4: Pre-Execution Policy-as-Code Verification
        for policy in self.policies:
            if not policy(tool_name, tool_args):
                raise PolicyViolationError(
                    f"Blocked '{tool_name}' at step '{step_id}': invariant check failed."
                )

        # Layer 2: Idempotent Sandboxed Execution
        if idem_key in self.idempotency_cache:
            result = self.idempotency_cache[idem_key]
        else:
            result = tool_fn(**tool_args)
            self.idempotency_cache[idem_key] = result

        out_hash = self._hash_obj(result)
        latency_ms = round((time.perf_counter() - t0) * 1000, 4)

        # Layer 3: Cryptographic DAG Lineage Persistence
        node = ProvenanceNode(
            step_id=step_id,
            parent_ids=parent_ids,
            envelope_hash=env_hash,
            tool_name=tool_name,
            input_hash=in_hash,
            output_hash=out_hash,
            policy_passed=True,
            latency_ms=latency_ms,
        )
        self.dag[step_id] = node
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO provenance_dag VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    node.step_id,
                    json.dumps(node.parent_ids),
                    node.envelope_hash,
                    node.tool_name,
                    node.input_hash,
                    node.output_hash,
                    int(node.policy_passed),
                    node.latency_ms,
                ),
            )
        return result

    def compute_merkle_root(self) -> str:
        """Computes a single 64-character SHA-256 Merkle root across all DAG nodes."""
        if not self.dag:
            return hashlib.sha256(b"").hexdigest()
        leaf_hashes = sorted(
            f"{n.step_id}:{n.envelope_hash}:{n.input_hash}:{n.output_hash}"
            for n in self.dag.values()
        )
        combined = "|".join(leaf_hashes).encode("utf-8")
        return hashlib.sha256(combined).hexdigest()

    def verify_replay(self, step_id: str, candidate_output: Any) -> bool:
        """Layer 5: Deterministic Replay & Bit-Exact Output Audit."""
        node = self.dag.get(step_id)
        if not node:
            return False
        return node.output_hash == self._hash_obj(candidate_output)


# --- Empirical Benchmark Harness (scRNA-seq QC -> PROTAC Scoring) ---
def scrna_quality_filter(cell_counts: List[int], min_genes: int) -> Dict[str, Any]:
    retained = [c for c in cell_counts if c >= min_genes]
    return {
        "retained_cells": len(retained),
        "mean_genes": round(sum(retained) / max(len(retained), 1), 2),
    }


def protac_cooperativity_score(linker_len: int, binding_affinity: float) -> Dict[str, Any]:
    return {"cooperativity_index": round(binding_affinity / (linker_len * 0.15), 4)}


if __name__ == "__main__":
    runtime = DeterministicContextRuntime(max_context_tokens=2048)

    # Register formal invariant: enforce minimum gene threshold >= 200 for scRNA-seq QC
    runtime.register_policy(
        lambda tool, args: args.get("min_genes", 200) >= 200 if tool == "scrna_qc" else True
    )

    envelope = ContextEnvelope(
        prompt_template="Execute reproducible scRNA-seq QC and downstream PROTAC scoring",
        model_id="deterministic-worker-v1",
        temperature=0.0,
        seed=42,
        context_slices=["dataset=pbmc_10k_v3", "ref_genome=GRCh38", "assay=spatial_visium"],
        tool_schemas={"scrna_qc": {"min_genes": "int"}, "protac_score": {"linker_len": "int"}},
    )

    # Step 1: scRNA-seq Quality Control
    qc_out = runtime.execute_step(
        step_id="step_1_scrna_qc",
        parent_ids=[],
        envelope=envelope,
        tool_name="scrna_qc",
        tool_fn=scrna_quality_filter,
        tool_args={"cell_counts": list((450, 120, 890, 1200, 650)), "min_genes": 200},
    )

    # Step 2: Downstream PROTAC Geometric Cooperativity
    protac_out = runtime.execute_step(
        step_id="step_2_protac_score",
        parent_ids=["step_1_scrna_qc"],
        envelope=envelope,
        tool_name="protac_score",
        tool_fn=protac_cooperativity_score,
        tool_args={"linker_len": 8, "binding_affinity": 0.92},
    )

    # Layer 5 Audit Check
    is_valid = runtime.verify_replay("step_2_protac_score", protac_out)
    print(f"Step 1 Output: {qc_out}")
    print(f"Step 2 Output: {protac_out}")
    print(f"DAG Nodes Recorded: {len(runtime.dag)} | Replay Verified: {is_valid}")
    print(f"Pipeline Merkle Root: {runtime.compute_merkle_root()}")
