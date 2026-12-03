from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

#import httpx
from pydantic import BaseModel, Field


class PolicyClause(BaseModel):
    clause_id: str = "CLS-UNKNOWN"
    category: str = "General"
    clause_text: str = ""


class DenialSchema(BaseModel):
    denial_id: str | None = None
    claim_id: str | None = None
    denial_reason_code: str | None = None
    denial_summary: str = ""
    cited_clause_ids: list[str] = Field(default_factory=list)


class EobSchema(BaseModel):
    eob_id: str | None = None
    claim_id: str | None = None
    patient_id: str | None = None
    service_date: str | None = None
    billed_amount: float | None = None
    allowed_amount: float | None = None
    paid_amount: float | None = None
    adjudication_notes: str = ""


class PolicySchema(BaseModel):
    policy_id: str | None = None
    payer_name: str | None = None
    effective_date: str | None = None
    clauses: list[PolicyClause] = Field(default_factory=list)


SCHEMAS: dict[str, type[BaseModel]] = {
    "denial": DenialSchema,
    "eob": EobSchema,
    "policy": PolicySchema,
}


def _heuristic_text_to_json(doc_type: str, friendly_text: str) -> dict[str, Any]:
    claim_match = re.search(r"\bCLM[-_ ]?\d+\b", friendly_text, re.IGNORECASE)
    claim_id = claim_match.group(0).upper().replace(" ", "-") if claim_match else None
    clause_ids = sorted(
        set(m.group(0).upper() for m in re.finditer(r"\bCLS[-_ ]?\d+\b", friendly_text, re.IGNORECASE))
    )

    if doc_type == "denial":
        denial_match = re.search(r"\bDEN[-_ ]?\d+\b", friendly_text, re.IGNORECASE)
        code_match = re.search(r"\b(?:CO|PR|OA|PI)-\d+\b", friendly_text, re.IGNORECASE)
        return DenialSchema(
            denial_id=denial_match.group(0).upper().replace(" ", "-") if denial_match else None,
            claim_id=claim_id,
            denial_reason_code=code_match.group(0).upper() if code_match else None,
            denial_summary=friendly_text.strip(),
            cited_clause_ids=clause_ids,
        ).model_dump()

    if doc_type == "eob":
        eob_match = re.search(r"\bEOB[-_ ]?\d+\b", friendly_text, re.IGNORECASE)
        pat_match = re.search(r"\bPAT[-_ ]?\d+\b", friendly_text, re.IGNORECASE)
        date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", friendly_text)
        amounts = [float(x.replace(",", "")) for x in re.findall(r"\$\s*([\d,]+(?:\.\d{1,2})?)", friendly_text)]
        return EobSchema(
            eob_id=eob_match.group(0).upper().replace(" ", "-") if eob_match else None,
            claim_id=claim_id,
            patient_id=pat_match.group(0).upper().replace(" ", "-") if pat_match else None,
            service_date=date_match.group(0) if date_match else None,
            billed_amount=amounts[0] if len(amounts) >= 1 else None,
            allowed_amount=amounts[1] if len(amounts) >= 2 else None,
            paid_amount=amounts[2] if len(amounts) >= 3 else None,
            adjudication_notes=friendly_text.strip(),
        ).model_dump()

    pol_match = re.search(r"\bPOL[-_ ]?\d+\b", friendly_text, re.IGNORECASE)
    clauses = [
        PolicyClause(clause_id=cid, clause_text=friendly_text.strip())
        for cid in (clause_ids or ["CLS-UNKNOWN"])
    ]
    return PolicySchema(
        policy_id=pol_match.group(0).upper().replace(" ", "-") if pol_match else None,
        clauses=clauses,
    ).model_dump()


def convert_friendly_text_to_json(
    doc_type: Literal["denial", "eob", "policy"],
    friendly_text: str,
) -> dict[str, Any]:
    """Convert plain/friendly user text into structured JSON matching the document schema."""
    if doc_type not in SCHEMAS:
        raise ValueError(f"Unsupported doc_type: {doc_type}")

    schema_cls = SCHEMAS[doc_type]
    llm_url = os.getenv("LLM_EXTRACTION_URL", "").rstrip("/")
    llm_model = os.getenv("LLM_EXTRACTION_MODEL", "default")

    if not llm_url:
        return _heuristic_text_to_json(doc_type, friendly_text)

    '''
    prompt = (
        f"Convert the following plain-language healthcare '{doc_type}' notes into structured JSON.\n"
        f"Return ONLY valid JSON matching this schema:\n"
        f"{json.dumps(schema_cls.model_json_schema(), indent=2)}\n\n"
        f"User Text:\n{friendly_text[:10000]}"
    )

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{llm_url}/v1/chat/completions",
                json={
                    "model": llm_model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": "You convert plain text into strictly valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            raw_out = resp.json()["choices"][0]["message"]["content"].strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out, flags=re.IGNORECASE).strip()
        validated = schema_cls.model_validate(json.loads(cleaned))
        return validated.model_dump()
    
    except Exception:
        return _heuristic_text_to_json(doc_type, friendly_text)
    '''