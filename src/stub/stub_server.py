"""Calibrated stub of the VM 5 llama.cpp inference endpoint.

OpenAI-compatible (POST /v1/chat/completions, GET /health, GET /v1/models).
No model runs: each request just waits for as long as the real CPU endpoint
would take, then returns a response with the same shape as llama.cpp's.

Latency model (from the -c 16384 run in the latency note):
    base seconds = input_tokens / PREFILL_TPS + output_tokens / DECODE_TPS
    input_tokens  ~ characters in messages / CHARS_PER_TOKEN (5.1, measured on
                    bench_prompts.json against the server's prompt_tokens)
    output_tokens  = profile: JSON schema -> extraction (73); otherwise
                     max_tokens <= 200 -> critique (100), else draft (350)

Modes (STUB_MODE):
    low  - CPU tier. STUB_SLOTS slots (default 4). While n requests run at once,
           each progresses at 1/slowdown(n) of full speed (1.0x, 1.6x, 2.8x for
           1, 2, 4). The slowdown is re-evaluated continuously, so a request
           speeds up when others finish. Extra requests queue for a free slot.
    high - STUB_SLOTS slots (default 32) and no slowdown.

Run with ONE uvicorn worker: slots and the queue live in process memory.

    STUB_MODE=low uvicorn stub_server:app --app-dir src/stub --host 0.0.0.0 --port 8090 --workers 1
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


# --------------------------------------------------------------------------
# Configuration (all from environment variables)
# --------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _parse_slowdown(spec: str) -> dict[int, float]:
    """'1:1.0,2:1.6,4:2.8' -> {1: 1.0, 2: 1.6, 4: 2.8}"""
    out: dict[int, float] = {}
    for part in spec.split(","):
        n, f = part.split(":")
        out[int(n)] = float(f)
    if 1 not in out:
        out[1] = 1.0
    return out


@dataclass
class Config:
    mode: str = field(default_factory=lambda: os.environ.get("STUB_MODE", "low").lower())
    slots: int = 0
    prefill_tps: float = field(default_factory=lambda: _env_float("STUB_PREFILL_TPS", 155.0))
    decode_tps: float = field(default_factory=lambda: _env_float("STUB_DECODE_TPS", 17.0))
    chars_per_token: float = field(default_factory=lambda: _env_float("STUB_CHARS_PER_TOKEN", 5.1))
    out_extraction: int = field(default_factory=lambda: _env_int("STUB_OUT_EXTRACTION", 73))
    out_critique: int = field(default_factory=lambda: _env_int("STUB_OUT_CRITIQUE", 100))
    out_draft: int = field(default_factory=lambda: _env_int("STUB_OUT_DRAFT", 350))
    # No JSON schema: max_tokens at or below this -> critique, above -> draft.
    # The benchmark sends critique 100, draft 350 (extraction 120, with a schema).
    critique_max: int = field(default_factory=lambda: _env_int("STUB_CRITIQUE_MAX_TOKENS", 200))
    slowdown: dict[int, float] = field(
        default_factory=lambda: _parse_slowdown(os.environ.get("STUB_SLOWDOWN", "1:1.0,2:1.6,4:2.8"))
    )
    jitter: float = field(default_factory=lambda: _env_float("STUB_JITTER", 0.02))
    seed: int = field(default_factory=lambda: _env_int("STUB_SEED", 516))
    # Multiply every delay by this. 1.0 = real time; 0.01 for fast unit tests.
    time_scale: float = field(default_factory=lambda: _env_float("STUB_TIME_SCALE", 1.0))
    tick: float = field(default_factory=lambda: _env_float("STUB_TICK_SECONDS", 0.05))
    model_name: str = field(default_factory=lambda: os.environ.get("STUB_MODEL_NAME", "stub-llama-cpu"))
    # Fraction of first drafts that cite no clause, so appeal_graph's rule-based
    # critique sends them back for one revision. 0 = every draft passes critique.
    revision_rate: float = field(default_factory=lambda: _env_float("STUB_REVISION_RATE", 0.0))

    def __post_init__(self) -> None:
        if self.mode not in ("low", "high"):
            raise ValueError(f"STUB_MODE must be 'low' or 'high', got {self.mode!r}")
        default_slots = 4 if self.mode == "low" else 32
        self.slots = _env_int("STUB_SLOTS", default_slots)

    def slowdown_for(self, n: int) -> float:
        """Slowdown factor for n concurrent requests; linear interpolation
        between measured points (3 users -> 2.2x with the defaults), linear
        extrapolation past the last point."""
        if self.mode == "high" or n <= 1:
            return 1.0
        pts = sorted(self.slowdown.items())
        if n in self.slowdown:
            return self.slowdown[n]
        for (n0, f0), (n1, f1) in zip(pts, pts[1:]):
            if n0 < n < n1:
                return f0 + (f1 - f0) * (n - n0) / (n1 - n0)
        (n0, f0), (n1, f1) = pts[-2], pts[-1]
        return f1 + (f1 - f0) * (n - n1) / (n1 - n0)


# --------------------------------------------------------------------------
# Request interpretation
# --------------------------------------------------------------------------

def message_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages or []:
        content = m.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):  # OpenAI content parts
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
    return total


def extract_schema(response_format: Any) -> dict[str, Any] | None:
    """Accepts both shapes llama.cpp understands:
    {"type": "json_schema", "json_schema": {"schema": {...}}}
    {"type": "json_object", "schema": {...}}"""
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") == "json_schema":
        js = response_format.get("json_schema") or {}
        return js.get("schema") or js or None
    if isinstance(response_format.get("schema"), dict):
        return response_format["schema"]
    return None


def pick_profile(cfg: Config, body: dict[str, Any], schema: dict | None) -> tuple[str, int]:
    """Returns (profile_name, output_tokens). A JSON schema (or json_object)
    means extraction; otherwise max_tokens decides critique vs draft."""
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or body.get("n_predict")
    if schema is not None or (body.get("response_format") or {}).get("type") == "json_object":
        name, out = "extraction", cfg.out_extraction
    elif max_tokens is None or max_tokens > cfg.critique_max:
        name, out = "draft", cfg.out_draft
    else:
        name, out = "critique", cfg.out_critique
    if isinstance(max_tokens, int) and max_tokens > 0:
        out = min(out, max_tokens)  # never "generate" more than allowed
    return name, out


# --------------------------------------------------------------------------
# Schema-valid fixed objects
# --------------------------------------------------------------------------

def _resolve_ref(ref: str, root: dict) -> dict:
    node: Any = root
    for part in ref.lstrip("#/").split("/"):
        node = node[part]
    return node


def sample_from_schema(schema: dict, root: dict | None = None, depth: int = 0) -> Any:
    """Deterministic value that validates against common JSON-schema features
    (object/array/string/number/integer/boolean/null, enum, const, $ref,
    anyOf/oneOf/allOf, min/max constraints, required)."""
    root = root if root is not None else schema
    if depth > 12:
        return None
    if "$ref" in schema:
        return sample_from_schema(_resolve_ref(schema["$ref"], root), root, depth + 1)
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    if "default" in schema:
        return schema["default"]
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"] or schema[key]
            return sample_from_schema(options[0], root, depth + 1)
    if "allOf" in schema:
        merged: dict = {}
        for s in schema["allOf"]:
            s = _resolve_ref(s["$ref"], root) if "$ref" in s else s
            for k, v in s.items():
                if k == "properties":
                    merged.setdefault("properties", {}).update(v)
                elif k == "required":
                    merged.setdefault("required", []).extend(v)
                else:
                    merged[k] = v
        return sample_from_schema(merged, root, depth + 1)

    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), t[0])
    if t is None:
        t = "object" if "properties" in schema else "string"

    if t == "object":
        props = schema.get("properties", {})
        # include every property so downstream code finds all the fields
        return {k: sample_from_schema(v, root, depth + 1) for k, v in props.items()}
    if t == "array":
        n = max(schema.get("minItems", 1), 1)
        if "maxItems" in schema:
            n = min(n, schema["maxItems"])
        items = schema.get("items", {"type": "string"})
        return [sample_from_schema(items, root, depth + 1) for _ in range(n)]
    if t == "string":
        fmt = schema.get("format")
        if fmt == "date":
            s = "2026-01-01"
        elif fmt == "date-time":
            s = "2026-01-01T00:00:00Z"
        elif fmt == "email":
            s = "stub@example.com"
        elif fmt == "uuid":
            s = "00000000-0000-4000-8000-000000000000"
        else:
            s = "stub"
        lo, hi = schema.get("minLength", 0), schema.get("maxLength")
        if len(s) < lo:
            s = s + "x" * (lo - len(s))
        if hi is not None:
            s = s[:hi]
        return s
    if t in ("integer", "number"):
        lo = schema.get("minimum", schema.get("exclusiveMinimum", 0))
        if "exclusiveMinimum" in schema and isinstance(schema["exclusiveMinimum"], (int, float)):
            lo = schema["exclusiveMinimum"] + 1
        hi = schema.get("maximum")
        v = lo if lo is not None else 0
        if hi is not None and v > hi:
            v = hi
        return int(v) if t == "integer" else float(v)
    if t == "boolean":
        return False
    if t == "null":
        return None
    return None


FILLER = (
    "This is placeholder text from the calibrated stub endpoint. It stands in "
    "for model output so the pipeline can run end to end without inference. "
)


CLAUSE_ID_RE = re.compile(r"\bCLS-\d+\b")


def filler_text(n_tokens: int, chars_per_token: float, cite: list[str] | None = None) -> str:
    """Filler of about n_tokens. If clause IDs are given, it opens by citing them
    (no quotation marks), which passes draft_critique.critique_draft: a valid
    clause ID, no unverifiable quotes, and well under 350 words."""
    n_chars = int(n_tokens * chars_per_token)
    head = ("Per policy clause " + ", ".join(cite) + ", this denial should be reconsidered. ") if cite else ""
    reps = n_chars // len(FILLER) + 1
    return (head + FILLER * reps)[:max(n_chars, len(head))].rstrip()


# --------------------------------------------------------------------------
# Scheduler: slots + processor-sharing slowdown
# --------------------------------------------------------------------------

class Scheduler:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.sem = asyncio.Semaphore(cfg.slots)
        self.running = 0
        self.waiting = 0
        self.rng = random.Random(cfg.seed)

    def jitter(self) -> float:
        j = self.cfg.jitter
        return 1.0 + self.rng.uniform(-j, j) if j > 0 else 1.0

    async def run(self, base_seconds: float, on_progress=None) -> dict[str, float]:
        """Wait in the queue for a slot, then 'compute' base_seconds of work.
        on_progress(fraction_done) is awaited each tick (used for streaming)."""
        enq = time.perf_counter()
        self.waiting += 1
        try:
            await self.sem.acquire()
        finally:
            self.waiting -= 1
        start = time.perf_counter()
        self.running += 1
        try:
            work = base_seconds * self.jitter() * self.cfg.time_scale
            done = 0.0
            last = time.perf_counter()
            while done < work:
                # never oversleep the remaining work at the current speed
                factor = self.cfg.slowdown_for(self.running)
                await asyncio.sleep(min(self.cfg.tick, (work - done) * factor))
                now = time.perf_counter()
                factor = self.cfg.slowdown_for(self.running)
                done += (now - last) / factor
                last = now
                if on_progress is not None:
                    await on_progress(min(done / work, 1.0) if work > 0 else 1.0)
        finally:
            self.running -= 1
            self.sem.release()
        end = time.perf_counter()
        return {"queue_s": start - enq, "service_s": end - start}


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------

def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config()
    app = FastAPI(title="ICAE-Cloud calibrated inference stub")
    state: dict[str, Scheduler] = {}

    def sched() -> Scheduler:
        # created lazily so the semaphore binds to uvicorn's event loop
        if "s" not in state:
            state["s"] = Scheduler(cfg)
        return state["s"]

    @app.get("/health")
    async def health():
        s = sched()
        return {
            "status": "ok",
            "mode": cfg.mode,
            "slots_total": cfg.slots,
            "slots_idle": cfg.slots - s.running,
            "slots_processing": s.running,
            "requests_waiting": s.waiting,
        }

    def est_tokens(text: str) -> int:
        return max(1, round(len(text) / cfg.chars_per_token))

    # llama.cpp-native endpoints that run_concurrency.py's context check reads
    @app.post("/tokenize")
    async def tokenize(request: Request):
        body = await request.json()
        return {"tokens": list(range(est_tokens(body.get("content") or "")))}

    @app.get("/props")
    async def props():
        # 16384 = the real shared KV pool, so the context check does not
        # wrongly flag the 4-user burst the way the real /props (8192) does
        return {"default_generation_settings": {"n_ctx": 16384}, "total_slots": cfg.slots,
                "model_path": cfg.model_name, "stub": True, "mode": cfg.mode}

    @app.get("/slots")
    async def slots():
        s = sched()
        return [{"id": i, "n_ctx": 16384, "is_processing": i < s.running} for i in range(cfg.slots)]

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": cfg.model_name, "object": "model", "owned_by": "stub"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        schema = extract_schema(body.get("response_format"))
        profile, out_tokens = pick_profile(cfg, body, schema)
        in_tokens = max(1, round(message_chars(messages) / cfg.chars_per_token))
        prefill_s = in_tokens / cfg.prefill_tps
        decode_s = out_tokens / cfg.decode_tps
        base_s = prefill_s + decode_s

        if schema is not None:
            content = json.dumps(sample_from_schema(schema))
        elif (body.get("response_format") or {}).get("type") == "json_object":
            content = "{}"
        else:
            # Path A drafts (draft_critique.draft_appeal): cite the first retrieved
            # clause so the rule-based critique passes, except for a seeded
            # STUB_REVISION_RATE share of first drafts. Revisions always cite.
            user_text = " ".join(m.get("content", "") for m in messages
                                 if m.get("role") == "user" and isinstance(m.get("content"), str))
            ids = list(dict.fromkeys(CLAUSE_ID_RE.findall(user_text)))[:1]
            is_revision = "Revision instructions" in user_text
            if ids and not is_revision and sched().rng.random() < cfg.revision_rate:
                ids = []
            content = filler_text(out_tokens, cfg.chars_per_token, ids)

        # like llama.cpp: a reply that used the whole max_tokens budget stopped at "length"
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or body.get("n_predict")
        finish = "length" if schema is None and max_tokens == out_tokens else "stop"
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model = body.get("model") or cfg.model_name
        usage = {"prompt_tokens": in_tokens, "completion_tokens": out_tokens,
                 "total_tokens": in_tokens + out_tokens}
        headers = {"X-Stub-Profile": profile, "X-Stub-Base-Seconds": f"{base_s:.3f}"}

        def timings(t: dict[str, float]) -> dict[str, float]:
            # same keys llama.cpp returns; split service time pro rata
            svc_ms = t["service_s"] * 1000 / cfg.time_scale if cfg.time_scale else 0.0
            p_ms = svc_ms * prefill_s / base_s
            d_ms = svc_ms - p_ms
            return {
                "prompt_n": in_tokens, "prompt_ms": round(p_ms, 3),
                "prompt_per_second": round(in_tokens / (p_ms / 1000), 3) if p_ms else 0.0,
                "predicted_n": out_tokens, "predicted_ms": round(d_ms, 3),
                "predicted_per_second": round(out_tokens / (d_ms / 1000), 3) if d_ms else 0.0,
                "queue_ms": round(t["queue_s"] * 1000 / (cfg.time_scale or 1), 3),
            }

        if not body.get("stream"):
            t = await sched().run(base_s)
            return JSONResponse(
                {
                    "id": cid, "object": "chat.completion", "created": created, "model": model,
                    "system_fingerprint": "stub",
                    "choices": [{"index": 0, "finish_reason": finish,
                                 "message": {"role": "assistant", "content": content}}],
                    "usage": usage,
                    "timings": timings(t),
                },
                headers=headers,
            )

        # ---- streaming (SSE), chunks released as decode progresses ----
        queue: asyncio.Queue = asyncio.Queue()
        prefill_frac = prefill_s / base_s
        n_chunks = max(1, out_tokens)
        piece = max(1, len(content) // n_chunks)
        pieces = [content[i:i + piece] for i in range(0, len(content), piece)] or [""]
        sent = {"n": 0}

        def chunk(delta: dict, finish: str | None = None, extra: dict | None = None) -> str:
            obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if extra:
                obj.update(extra)
            return f"data: {json.dumps(obj)}\n\n"

        async def on_progress(frac: float):
            if frac < prefill_frac:
                return
            dec = (frac - prefill_frac) / (1 - prefill_frac) if prefill_frac < 1 else 1.0
            target = int(dec * len(pieces))
            while sent["n"] < target:
                await queue.put(chunk({"content": pieces[sent["n"]]}))
                sent["n"] += 1

        async def worker():
            await queue.put(chunk({"role": "assistant", "content": ""}))
            t = await sched().run(base_s, on_progress)
            while sent["n"] < len(pieces):
                await queue.put(chunk({"content": pieces[sent["n"]]}))
                sent["n"] += 1
            await queue.put(chunk({}, finish, {"usage": usage, "timings": timings(t)}))
            await queue.put("data: [DONE]\n\n")
            await queue.put(None)

        async def gen():
            task = asyncio.create_task(worker())
            try:
                while (item := await queue.get()) is not None:
                    yield item
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("STUB_HOST", "0.0.0.0"),
                port=int(os.environ.get("STUB_PORT", "8090")), workers=1)
