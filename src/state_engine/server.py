import os
from typing import Optional
from urllib.parse import quote_plus

from fastapi import FastAPI, HTTPException
from langgraph.types import Command
import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel

from src.pipeline.rls_checkpointer import create_rls_graph, get_app_db_uri

from dotenv import load_dotenv
import json
import redis

load_dotenv()

app = FastAPI(title="ICAE-Cloud VM3 State Engine")

REDIS_URL = os.getenv("REDIS_URL") or os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
progress_redis = redis.Redis.from_url(REDIS_URL, decode_responses=True)

class RunGraphRequest(BaseModel):
    appeal_id: str
    tenant_id: str
    denial_id: str
    eob_id: str
    policy_id: str


class ResumeGraphRequest(BaseModel):
    appeal_id: str
    tenant_id: str
    approved: bool = True
    draft_text: Optional[str] = None


def _get_db_url() -> str:
    if os.environ.get("APP_DB_URI"):
        return os.environ["APP_DB_URI"]
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]

    host = os.environ["DB_HOST"]
    port = os.environ.get("DB_PORT", "5432")
    name = os.environ["DB_NAME"]
    user = os.environ["DB_USER"]
    password = quote_plus(os.environ["DB_PASSWORD"])
    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


def _load_claim_input(tenant_id: str, denial_id: str, eob_id: str, policy_id: str) -> dict:
    db_url = _get_db_url()
    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT set_config('app.current_tenant_id', %s, true);", (tenant_id,))
            cur.execute(
                "SELECT id, doc_type, content, metadata FROM documents WHERE id IN (%s, %s, %s);",
                (denial_id, eob_id, policy_id),
            )
            rows = cur.fetchall()
        conn.commit()

    by_type = {r["doc_type"]: r for r in rows}
    denial = by_type.get("denial", {})
    eob = by_type.get("eob", {})
    policy = by_type.get("policy", {})

    denial_text = denial.get("content", "")
    eob_text = eob.get("content", "")
    policy_text = policy.get("content", "")

    return {
        "claim_id": denial_id,
        "denial_text": denial_text,
        "denial_details": denial_text,
        "eob_text": eob_text,
        "policy_text": policy_text,
        "denial_metadata": denial.get("metadata") or {},
        "eob_metadata": eob.get("metadata") or {},
        "policy_metadata": policy.get("metadata") or {},
    }


def _format_graph_output(
    appeal_id: str,
    tenant_id: str,
    final_state: dict,
    completed_nodes: list[str] | None = None,
) -> dict:
    submission_status = final_state.get("submission_status")
    status = "submitted" if submission_status == "submitted" else "awaiting_approval"
    nodes = completed_nodes or []

    if status == "submitted":
        current_node = "submit"
    elif status == "awaiting_approval":
        current_node = "interrupt_review"
    else:
        current_node = nodes[-1] if nodes else None

    return {
        "appeal_id": appeal_id,
        "tenant_id": tenant_id,
        "status": status,
        "submission_status": submission_status or "",
        "draft_text": final_state.get("draft_text", ""),
        "grounding_status": final_state.get("grounding_status", ""),
        "critique_feedback": final_state.get("critique_feedback", ""),
        "revision_count": final_state.get("revision_count", 0),
        "completed_nodes": nodes,
        "current_node": current_node,
    }

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/graph/run")
def run_graph(req: RunGraphRequest):
    claim = _load_claim_input(req.tenant_id, req.denial_id, req.eob_id, req.policy_id)
    uri = get_app_db_uri()

    graph, checkpoint_conn, retrieve_conn = create_rls_graph(
        tenant_id=req.tenant_id,
        app_db_uri=uri,
        run_setup=False,
    )
    try:
        config = {"configurable": {"thread_id": req.appeal_id}}
        final_state, completed_nodes = _stream_graph(
            graph,
            {
                "tenant_id": req.tenant_id,
                "claim": claim,
                "revision_count": 0,
            },
            config=config,
            appeal_id=req.appeal_id,
        )
        return _format_graph_output(
            req.appeal_id,
            req.tenant_id,
            final_state,
            completed_nodes=completed_nodes,
        )
    finally:
        retrieve_conn.close()
        checkpoint_conn.close()

@app.post("/graph/resume")
def resume_graph(req: ResumeGraphRequest):
    resume_payload: dict = {"approved": bool(req.approved)}
    if req.draft_text is not None:
        resume_payload["draft_text"] = req.draft_text

    uri = get_app_db_uri()
    graph, checkpoint_conn, retrieve_conn = create_rls_graph(
        tenant_id=req.tenant_id,
        app_db_uri=uri,
        run_setup=False,
    )
    try:
        config = {"configurable": {"thread_id": req.appeal_id}}
        current = graph.get_state(config)
        if not current or not current.values:
            raise HTTPException(
                status_code=404,
                detail=f"No saved checkpoint found for thread_id={req.appeal_id} and tenant_id={req.tenant_id}.",
            )

        final_state, completed_nodes = _stream_graph(
            graph,
            Command(resume=resume_payload),
            config=config,
            appeal_id=req.appeal_id,
        )
        return _format_graph_output(
            req.appeal_id,
            req.tenant_id,
            final_state,
            completed_nodes=completed_nodes,
        )

        return _format_graph_output(req.appeal_id, req.tenant_id, final_state)
    finally:
        retrieve_conn.close()
        checkpoint_conn.close()



def _publish_progress(appeal_id: str, current_node: str | None, completed_nodes: list[str], state_phase: str):
    key = f"appeal_progress:{appeal_id}"
    progress_redis.set(
        key,
        json.dumps({
            "current_node": current_node,
            "completed_nodes": completed_nodes,
            "state_phase": state_phase,
        }),
        ex=3600,
    )


def _stream_graph(graph, input_or_command, config: dict, appeal_id: str) -> tuple[dict, list[str]]:
    merged_state: dict = {}
    completed_nodes: list[str] = []

    # Seed any prior completed nodes if resuming after interrupt_review
    existing_raw = progress_redis.get(f"appeal_progress:{appeal_id}")
    if existing_raw:
        try:
            prior = json.loads(existing_raw)
            completed_nodes = list(prior.get("completed_nodes") or [])
        except json.JSONDecodeError:
            completed_nodes = []

    _publish_progress(
        appeal_id=appeal_id,
        current_node=completed_nodes[-1] if completed_nodes else "ingest",
        completed_nodes=completed_nodes,
        state_phase="running",
    )

    for chunk in graph.stream(input_or_command, config=config, stream_mode="updates"):
        if not isinstance(chunk, dict):
            continue
        for node_name, node_output in chunk.items():
            if node_name == "__interrupt__":
                if "interrupt_review" not in completed_nodes:
                    completed_nodes.append("interrupt_review")
                _publish_progress(
                    appeal_id=appeal_id,
                    current_node="interrupt_review",
                    completed_nodes=completed_nodes,
                    state_phase="awaiting_approval",
                )
                continue

            if isinstance(node_output, dict):
                merged_state.update(node_output)

            if node_name not in completed_nodes:
                completed_nodes.append(node_name)

            next_phase = "submitted" if merged_state.get("submission_status") == "submitted" else "running"
            _publish_progress(
                appeal_id=appeal_id,
                current_node=node_name,
                completed_nodes=completed_nodes,
                state_phase=next_phase,
            )

    # Pull authoritative checkpoint state so all keys from earlier nodes are present
    snap = graph.get_state(config)
    if snap and isinstance(snap.values, dict):
        full_state = {**snap.values, **merged_state}
    else:
        full_state = merged_state

    return full_state, completed_nodes