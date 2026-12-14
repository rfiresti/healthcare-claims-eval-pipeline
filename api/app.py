import json
import logging
import threading
import os
from pathlib import Path
import sys
from typing import Optional
from urllib.parse import quote_plus
from uuid import UUID, uuid4

from celery import Celery
from celery.result import AsyncResult
from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel
import redis

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")

from src.pipeline.ocr_extractor import extract_text_with_ocr
from src.pipeline.text_to_json import convert_friendly_text_to_json

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", CELERY_BROKER_URL)
CELERY_APPEAL_TASK = os.getenv(
    "CELERY_APPEAL_TASK", "src.worker.tasks.run_appeal_workflow"
)
CELERY_RESUME_TASK = os.getenv(
    "CELERY_RESUME_TASK", "src.worker.tasks.resume_appeal_workflow"
)

celery_client = Celery(
    "vm1_gateway_client",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

progress_client = redis.Redis.from_url(CELERY_BROKER_URL, decode_responses=True)

def _sync_celery_state(appeal_id: str, tenant_id: UUID) -> dict:
    record = APPEALS.get(appeal_id)
    if not record or record["tenant_id"] != str(tenant_id):
        raise HTTPException(status_code=404, detail="Appeal state not found for this session")

    task_id = record.get("task_id")
    if task_id and record.get("status") in {"queued", "running"}:
        raw_prog = progress_client.get(f"appeal_progress:{appeal_id}")
        if raw_prog:
            try:
                prog = json.loads(raw_prog)
                record["current_node"] = prog.get("current_node")
                record["completed_nodes"] = prog.get("completed_nodes") or []
                if prog.get("state_phase") == "running" and record.get("status") == "queued":
                    record["status"] = "running"
            except json.JSONDecodeError:
                pass

        res = AsyncResult(task_id, app=celery_client)
        if res.state == "STARTED":
            record["status"] = "running"
        elif res.state == "SUCCESS":
            payload = res.result if isinstance(res.result, dict) else {}
            record["status"] = payload.get("status", "awaiting_approval")
            if "draft_text" in payload:
                record["draft"] = payload["draft_text"]
            elif "draft" in payload:
                record["draft"] = payload["draft"]
            record["grounding_status"] = payload.get("grounding_status", "")
            record["completed_nodes"] = payload.get("completed_nodes") or record.get("completed_nodes") or []
            record["current_node"] = payload.get("current_node")
        elif res.state == "FAILURE":
            record["status"] = "failed"
            record["error_message"] = str(res.result)

    return record

def build_database_url() -> str:
    if os.getenv("DATABASE_URL"):
        return os.environ["DATABASE_URL"]

    host = os.environ["DB_HOST"]
    port = os.environ.get("DB_PORT", "5432")
    name = os.environ["DB_NAME"]
    user = os.environ["DB_USER"]
    password = quote_plus(os.environ["DB_PASSWORD"])
    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


DATABASE_URL = build_database_url()

app = FastAPI(title="ICAE-Cloud VM1 Gateway")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger("icae_gateway")
MAX_CONCURRENT_APPEALS = int(os.getenv("MAX_CONCURRENT_APPEALS", "8"))
_ACTIVE_APPEAL_LOCK = threading.Lock()
_ACTIVE_APPEAL_COUNT = 0

# in-memory state cache for status polling
# Postgres remains source of truth for RLS
APPEALS = {}


class DocInput(BaseModel):
    doc_type: str  # "denial", "eob", or "policy"
    source_name: str = "session_input.txt"
    content: str


class AppealRequest(BaseModel):
    denial_id: UUID
    eob_id: UUID
    policy_id: UUID


class ApprovalInput(BaseModel):
    approved: bool = True
    letter: str = ""
    draft_text: Optional[str] = None


def get_tenant(x_tenant_id: str = Header(...)) -> UUID:
    try:
        return UUID(x_tenant_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="X-Tenant-ID must be a valid UUID")


def run_as_tenant(
    tenant_id: UUID,
    query: str,
    params: tuple = (),
    fetch_one: bool = False,
    fetch_all: bool = False,
):
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT set_config('app.current_tenant_id', %s, true);",
                (str(tenant_id),),
            )
            cur.execute(query, params)
            result = None
            if fetch_one:
                result = cur.fetchone()
            elif fetch_all:
                result = cur.fetchall()
        conn.commit()
        return result


@app.get("/health")
def health():
    row = run_as_tenant(
        UUID("00000000-0000-0000-0000-000000000000"),
        "SELECT 1 AS ok;",
        fetch_one=True,
    )
    return {"status": "ok", "db_connected": row["ok"] == 1}


@app.post("/docs")
def create_doc(req: DocInput, x_tenant_id: str = Header(...)):
    tenant_id = get_tenant(x_tenant_id)
    doc_id = uuid4()

    structured_json = convert_friendly_text_to_json(req.doc_type, req.content)  # type: ignore[arg-type]
    metadata = {
        "input_mode": "friendly_text",
        "structured_json": structured_json,
    }

    return run_as_tenant(
        tenant_id,
        """
        INSERT INTO documents (id, tenant_id, doc_type, source_name, content, metadata)
        VALUES (%s, %s, %s, %s, %s, %s::jsonb)
        RETURNING id, tenant_id, doc_type, source_name, metadata, created_at;
        """,
        (
            str(doc_id),
            str(tenant_id),
            req.doc_type,
            req.source_name,
            req.content,
            json.dumps(metadata),
        ),
        fetch_one=True,
    )


MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB


@app.post("/docs/ocr")
async def ocr_pdf_for_review(
    file: UploadFile = File(...),
    x_tenant_id: str = Header(...),
):
    _ = get_tenant(x_tenant_id)
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 10 MB limit")
    if not pdf_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="File does not appear to be a valid PDF")

    extracted_text = extract_text_with_ocr(pdf_bytes)
    return {
        "filename": file.filename or "upload.pdf",
        "extracted_text": extracted_text,
    }


@app.post("/appeal/start", status_code=202)
def start_appeal(req: AppealRequest, x_tenant_id: str = Header(...)):
    global _ACTIVE_APPEAL_COUNT
    tenant_id = get_tenant(x_tenant_id)
    with _ACTIVE_APPEAL_LOCK:
        if _ACTIVE_APPEAL_COUNT >= MAX_CONCURRENT_APPEALS:
            logger.warning(
                "Rejecting /appeal/start with 503: active=%d limit=%d tenant=%s",
                _ACTIVE_APPEAL_COUNT,
                MAX_CONCURRENT_APPEALS,
                tenant_id,
            )
            raise HTTPException(status_code=503, detail="Server Busy (503)")
        _ACTIVE_APPEAL_COUNT += 1

    try:
        conversation_id = str(uuid4())

        run_as_tenant(
            tenant_id,
            "INSERT INTO conversations (id, tenant_id) VALUES (%s, %s);",
            (conversation_id, str(tenant_id)),
        )

        docs = run_as_tenant(
            tenant_id,
            "SELECT id, doc_type, content FROM documents WHERE id IN (%s, %s, %s);",
            (str(req.denial_id), str(req.eob_id), str(req.policy_id)),
            fetch_all=True,
        )

        draft = (
            f"Appeal / Conversation ID: {conversation_id}\n"
            f"Session Tenant ID: {tenant_id}\n"
            f"Documents found under this tenant: {len(docs)}\n\n"
            f"Draft Appeal: Please review this claim denial against the policy terms."
        )

        record = {
            "appeal_id": conversation_id,
            "tenant_id": str(tenant_id),
            "status": "awaiting_approval",
            "docs_found": len(docs),
            "draft": draft,
            "cited_clauses": [],       # Teammates can populate ["CLS-1042", ...] later
            "critique_passed": True,   # Teammates can set False if grounding check fails
            "critique_notes": "Placeholder critique check (LangGraph connection pending)",
        }
        APPEALS[conversation_id] = record
        return record
    finally:
        with _ACTIVE_APPEAL_LOCK:
            _ACTIVE_APPEAL_COUNT = max(0, _ACTIVE_APPEAL_COUNT - 1)


@app.get("/appeal/{appeal_id}/status")
def get_appeal_status(appeal_id: str, x_tenant_id: str = Header(...)):
    tenant_id = get_tenant(x_tenant_id)

    conv = run_as_tenant(
        tenant_id,
        "SELECT id FROM conversations WHERE id = %s;",
        (appeal_id,),
        fetch_one=True,
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Appeal not found for this session")

    return _sync_celery_state(appeal_id, tenant_id)


@app.get("/appeal/{appeal_id}")
def get_appeal(appeal_id: str, x_tenant_id: str = Header(...)):
    return get_appeal_status(appeal_id=appeal_id, x_tenant_id=x_tenant_id)


@app.post("/appeal/{appeal_id}/approve")
def approve_appeal(appeal_id: str, req: ApprovalInput, x_tenant_id: str = Header(...)):
    tenant_id = get_tenant(x_tenant_id)

    conv = run_as_tenant(
        tenant_id,
        "SELECT id FROM conversations WHERE id = %s;",
        (appeal_id,),
        fetch_one=True,
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Appeal not found for this session")

    existing = APPEALS.get(appeal_id, {})
    chosen_draft = req.draft_text if req.draft_text is not None else req.letter

    async_result = celery_client.send_task(
        CELERY_RESUME_TASK,
        kwargs={
            "appeal_id": appeal_id,
            "tenant_id": str(tenant_id),
            "approved": req.approved,
            "draft_text": chosen_draft,
        },
    )

    updated = {
        **existing,
        "appeal_id": appeal_id,
        "task_id": async_result.id,
        "tenant_id": str(tenant_id),
        "status": "running",
        "draft": chosen_draft,
        "error_message": None,
    }
    APPEALS[appeal_id] = updated
    return updated