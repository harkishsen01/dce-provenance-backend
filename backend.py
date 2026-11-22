import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dce_runtime import (
    ContextEnvelope,
    DeterministicContextRuntime,
    PolicyViolationError,
    protac_cooperativity_score,
    scrna_quality_filter,
)

app = FastAPI(title="DCE Cryptographic Provenance API")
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


@app.post("/api/execute")
def execute_pipeline(req: PipelineRequest):
    runtime = DeterministicContextRuntime(max_context_tokens=2048, db_path=":memory:")
    runtime.register_policy(
        lambda tool, args: args.get("min_genes", 200) >= 200 if tool == "scrna_qc" else True
    )

    envelope = ContextEnvelope(
        prompt_template="Execute reproducible scRNA-seq QC and downstream PROTAC scoring",
        model_id="deterministic-worker-v1",
        temperature=0.0,
        seed=42,
        context_slices=list(("dataset=pbmc_10k_v3", "ref_genome=GRCh38", "assay=spatial_visium")),
        tool_schemas={"scrna_qc": {"min_genes": "int"}, "protac_score": {"linker_len": "int"}},
    )

    try:
        qc_out = runtime.execute_step(
            step_id="step_1_scrna_qc",
            parent_ids=list(),
            envelope=envelope,
            tool_name="scrna_qc",
            tool_fn=scrna_quality_filter,
            tool_args={"cell_counts": list((450, 120, 890, 1200, 650)), "min_genes": req.min_genes},
        )

        protac_out = runtime.execute_step(
            step_id="step_2_protac_score",
            parent_ids=list(("step_1_scrna_qc",)),
            envelope=envelope,
            tool_name="protac_score",
            tool_fn=protac_cooperativity_score,
            tool_args={"linker_len": req.linker_len, "binding_affinity": req.binding_affinity},
        )

        audited_output = dict(protac_out)
        if req.simulate_tamper:
            audited_output["cooperativity_index"] = round(
                audited_output["cooperativity_index"] + 0.0001, 4
            )

        replay_ok = runtime.verify_replay("step_2_protac_score", audited_output)
        merkle_root = runtime.compute_merkle_root()

        nodes = [
            {
                "step_id": n.step_id,
                "parent_ids": n.parent_ids,
                "envelope_hash": n.envelope_hash,
                "input_hash": n.input_hash,
                "output_hash": n.output_hash,
                "latency_ms": n.latency_ms,
                "policy_passed": n.policy_passed,
            }
            for n in runtime.dag.values()
        ]

        return {
            "status": "SUCCESS",
            "qc_output": qc_out,
            "protac_output": audited_output,
            "replay_verified": replay_ok,
            "merkle_root": merkle_root,
            "dag_nodes": nodes,
        }

    except PolicyViolationError as exc:
        return {
            "status": "POLICY_BLOCKED",
            "error": str(exc),
            "replay_verified": False,
            "merkle_root": None,
            "dag_nodes": list(),
        }


if os.path.isdir("frontend/dist"):
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="static")
