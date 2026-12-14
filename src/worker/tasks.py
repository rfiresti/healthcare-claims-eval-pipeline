import os
import httpx

from src.worker.celery_app import celery_app

VM3_STATE_ENGINE_URL = os.getenv(
    "VM3_STATE_ENGINE_URL", "http://localhost:8001"
).rstrip("/")
REQUEST_TIMEOUT_SECONDS = float(os.getenv("VM3_TIMEOUT_SECONDS", "300"))


@celery_app.task(name="src.worker.tasks.run_appeal_workflow")
def run_appeal_workflow(
    appeal_id: str,
    tenant_id: str,
    denial_id: str,
    eob_id: str,
    policy_id: str,
) -> dict:
    url = f"{VM3_STATE_ENGINE_URL}/graph/run"
    payload = {
        "appeal_id": appeal_id,
        "tenant_id": tenant_id,
        "denial_id": denial_id,
        "eob_id": eob_id,
        "policy_id": policy_id,
    }
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


@celery_app.task(name="src.worker.tasks.resume_appeal_workflow")
def resume_appeal_workflow(
    appeal_id: str,
    tenant_id: str,
    approved: bool = True,
    draft_text: str | None = None,
) -> dict:
    url = f"{VM3_STATE_ENGINE_URL}/graph/resume"
    payload = {
        "appeal_id": appeal_id,
        "tenant_id": tenant_id,
        "approved": bool(approved),
        "draft_text": draft_text,
    }
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()