import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dce_benchmark import build_runtime, run_reference_benchmark
from dce_runtime import LineageError, PolicyViolationError

app = FastAPI(title="DCE Cryptographic Provenance API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PipelineRequest(BaseModel):
    min_genes: int = 200
    linker_len: int = 8
    binding_affinity: float = 0.92
    simulate_tamper: bool = False


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/execute")
def execute_pipeline(req: PipelineRequest):
    runtime = build_runtime(db_path=":memory:")
    try:
        out = run_reference_benchmark(
            runtime,
            min_genes=req.min_genes,
            linker_len=req.linker_len,
            binding_affinity=req.binding_affinity,
        )
        qc_out, protac_out = out["qc_output"], out["protac_output"]

        audited_output = dict(protac_out)
        if req.simulate_tamper:
            audited_output["cooperativity_index"] = round(
                audited_output["cooperativity_index"] + 0.0001, 4
            )

        replay_ok = runtime.verify_replay("step_2_protac_score", audited_output)
        merkle_root = runtime.compute_merkle_root()
        ledger_ok = runtime.audit_ledger(merkle_root)

        nodes = [
            {
                "step_id": n.step_id,
                "parent_ids": list(n.parent_ids),
                "tool_name": n.tool_name,
                "envelope_hash": n.envelope_hash,
                "input_hash": n.input_hash,
                "output_hash": n.output_hash,
                "leaf_hash": n.leaf_hash().hex(),
                "inclusion_proof": runtime.inclusion_proof(n.step_id),
                "latency_ms": n.latency_ms,
                "policy_passed": n.policy_passed,
            }
            for n in (runtime.dag[k] for k in sorted(runtime.dag))
        ]

        return {
            "status": "SUCCESS",
            "qc_output": qc_out,
            "protac_output": audited_output,
            "replay_verified": replay_ok,
            "ledger_audit_passed": ledger_ok,
            "merkle_root": merkle_root,
            "dag_nodes": nodes,
        }

    except (PolicyViolationError, LineageError) as exc:
        return {
            "status": "POLICY_BLOCKED",
            "error": str(exc),
            "replay_verified": False,
            "merkle_root": None,
            "dag_nodes": [],
        }
    finally:
        runtime.close()


if os.path.isdir("frontend/dist"):
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="static")
