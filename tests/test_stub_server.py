"""Tests for the calibrated inference stub (src/stub/stub_server.py). No VM needed:

    pytest -v tests/test_stub_server.py

Delays run at 1/100 of real time (STUB_TIME_SCALE), so the suite takes about 15 s.
The calibration tests replay the real benchmark prompts from
benchmarks/inference_latency/ and compare against the -c 16384 results.
"""
import asyncio
import json
import os
import statistics
import sys
import time

import httpx
import jsonschema
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "stub"))
from stub_server import Config, create_app, sample_from_schema   # noqa: E402

BENCH = os.path.join(ROOT, "benchmarks", "inference_latency")
PROMPTS = json.load(open(os.path.join(BENCH, "bench_prompts.json")))
SCALE = 0.01
CAPS = {"extraction": 120, "draft": 350, "critique": 100}       # as in run_benchmark.py
EXTRACTION_SCHEMA = {
    "type": "object", "required": ["denial_code", "provider", "dates", "amounts"],
    "properties": {"denial_code": {"type": "string"}, "provider": {"type": "string"},
                   "dates": {"type": "array", "items": {"type": "string"}},
                   "amounts": {"type": "array", "items": {"type": "number"}}}}


def make_app(monkeypatch, **env):
    base = {"STUB_TIME_SCALE": str(SCALE), "STUB_TICK_SECONDS": "0.002", "STUB_JITTER": "0"}
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return create_app(Config())


def run(app, coro_fn):
    async def main():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://stub", timeout=120) as c:
            return await coro_fn(c)
    return asyncio.run(main())


def body_for(profile, prompt):
    b = {"model": "x", "temperature": 0, "max_tokens": CAPS[profile], "cache_prompt": False,
         "messages": [{"role": "user", "content": prompt}]}
    if profile == "extraction":
        b["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": EXTRACTION_SCHEMA}}
    return b


async def timed(c, body):
    t0 = time.perf_counter()
    r = await c.post("/v1/chat/completions", json=body)
    r.raise_for_status()
    return (time.perf_counter() - t0) / SCALE, r


# ---- shape and profiles -------------------------------------------------------

def test_health_and_llama_endpoints(monkeypatch):
    async def go(c):
        h = (await c.get("/health")).json()
        assert h["status"] == "ok" and h["slots_total"] == 4
        p = (await c.get("/props")).json()
        assert p["total_slots"] == 4 and p["default_generation_settings"]["n_ctx"] == 16384
        assert len((await c.post("/tokenize", json={"content": "a" * 510})).json()["tokens"]) == 100
    run(make_app(monkeypatch), go)


@pytest.mark.parametrize("profile,out_tokens", [("extraction", 73), ("draft", 350), ("critique", 100)])
def test_profiles_match_benchmark_requests(monkeypatch, profile, out_tokens):
    async def go(c):
        _, r = await timed(c, body_for(profile, PROMPTS[profile][0]))
        d = r.json()
        assert r.headers["x-stub-profile"] == profile
        assert d["object"] == "chat.completion" and d["choices"][0]["message"]["role"] == "assistant"
        assert d["usage"]["completion_tokens"] == out_tokens
        assert d["choices"][0]["finish_reason"] == ("stop" if profile == "extraction" else "length")
        assert {"prompt_ms", "predicted_ms", "prompt_per_second", "predicted_per_second"} <= d["timings"].keys()
        if profile == "extraction":
            jsonschema.validate(json.loads(d["choices"][0]["message"]["content"]), EXTRACTION_SCHEMA)
    run(make_app(monkeypatch), go)


def test_json_object_form(monkeypatch):
    async def go(c):
        b = body_for("extraction", "x")
        b["response_format"] = {"type": "json_object", "schema": EXTRACTION_SCHEMA}
        _, r = await timed(c, b)
        jsonschema.validate(json.loads(r.json()["choices"][0]["message"]["content"]), EXTRACTION_SCHEMA)
    run(make_app(monkeypatch), go)


NESTED = {
    "type": "object",
    "properties": {
        "claim_id": {"type": "string", "minLength": 6},
        "codes": {"type": "array", "items": {"$ref": "#/$defs/code"}, "minItems": 1},
        "category": {"enum": ["medical", "pharmacy"]},
        "notes": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "amount": {"type": "number", "minimum": 0},
    },
    "required": ["claim_id", "codes", "category", "amount"],
    "additionalProperties": False,
    "$defs": {"code": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
}


def test_sample_validates_nested_schema():
    jsonschema.validate(sample_from_schema(NESTED), NESTED)


def test_streaming(monkeypatch):
    async def go(c):
        b = body_for("draft", "short prompt") | {"stream": True}
        async with c.stream("POST", "/v1/chat/completions", json=b) as r:
            lines = [l async for l in r.aiter_lines() if l.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        last = json.loads(lines[-2][6:])
        assert last["choices"][0]["finish_reason"] == "length" and last["usage"]["completion_tokens"] == 350
    run(make_app(monkeypatch), go)


# ---- calibration against the real -c 16384 runs --------------------------------

REAL_SINGLE = {"extraction": 9.2, "draft": 31.2, "critique": 20.0}   # p50, docs/week4_inference_latency.md
REAL_CONC = {1: 31.4, 2: 50.3, 4: 88.2}                              # draft p50 by users


@pytest.mark.parametrize("profile", ["extraction", "draft", "critique"])
def test_single_request_calibration(monkeypatch, profile):
    async def go(c):
        return [(await timed(c, body_for(profile, p)))[0] for p in PROMPTS[profile]]
    p50 = statistics.median(run(make_app(monkeypatch), go))
    assert abs(p50 - REAL_SINGLE[profile]) / REAL_SINGLE[profile] < 0.10, p50


@pytest.mark.parametrize("users", [1, 2, 4])
def test_concurrency_calibration(monkeypatch, users):
    async def go(c):
        walls = []
        for rnd in range(3):        # 3 rounds, like run_concurrency.py
            ps = [PROMPTS["draft"][(rnd * users + i) % len(PROMPTS["draft"])] for i in range(users)]
            walls += [t for t, _ in await asyncio.gather(*[timed(c, body_for("draft", p)) for p in ps])]
        return walls
    p50 = statistics.median(run(make_app(monkeypatch, STUB_MODE="low"), go))
    assert abs(p50 - REAL_CONC[users]) / REAL_CONC[users] < 0.10, p50


def test_fifth_request_queues(monkeypatch):
    async def go(c):
        res = await asyncio.gather(*[timed(c, body_for("draft", PROMPTS["draft"][0])) for _ in range(5)])
        return [r.json()["timings"]["queue_ms"] for _, r in res]
    queued = run(make_app(monkeypatch, STUB_MODE="low"), go)
    assert sum(q > 1000 for q in queued) == 1


def test_high_capacity_no_slowdown(monkeypatch):
    async def go(c):
        return [t for t, _ in await asyncio.gather(*[timed(c, body_for("draft", PROMPTS["draft"][0]))
                                                      for _ in range(12)])]
    walls = run(make_app(monkeypatch, STUB_MODE="high", STUB_SLOTS="16"), go)
    assert max(walls) < 1.10 * min(walls)


def test_jitter_is_small_and_seeded(monkeypatch):
    async def go(c):
        return [(await timed(c, body_for("critique", PROMPTS["critique"][0])))[0] for _ in range(15)]
    a = run(make_app(monkeypatch, STUB_JITTER="0.02", STUB_TICK_SECONDS="0.0005"), go)
    assert max(a) > min(a) and max(a) / min(a) < 1.08


# ---- Week 5 Path A graph (src/pipeline/extract.py, draft_critique.py) -----------

sys.path.insert(0, os.path.join(ROOT, "src", "pipeline"))
from extract import EXTRACT_SCHEMA as GRAPH_EXTRACT     # noqa: E402
from draft_critique import critique_draft               # noqa: E402

CLAUSES = [{"clause_id": "CLS-1002", "text": "Prior authorization is required within 14 days."},
           {"clause_id": "CLS-1003", "text": "Benefits are limited to 20 visits per year."}]


def graph_draft_body(revision=False):
    block = "\n".join(f"- [{c['clause_id']}] {c['text']}" for c in CLAUSES)
    note = "\nRevision instructions from critique (fix every item):\nNo clause cited" if revision else ""
    return {"temperature": 0.0, "max_tokens": 350, "messages": [
        {"role": "system", "content": "You are a healthcare appeals specialist."},
        {"role": "user", "content": f"Claim summary:\n{{}}\n\nRetrieved policy clauses (cite ONLY from these):\n{block}\n{note}"}]}


def test_graph_extraction_schema(monkeypatch):
    async def go(c):
        b = {"messages": [{"role": "user", "content": "{}"}], "response_format": GRAPH_EXTRACT,
             "temperature": 0.0, "max_tokens": 300}
        _, r = await timed(c, b)
        return r
    r = run(make_app(monkeypatch), go)
    assert r.headers["x-stub-profile"] == "extraction"
    out = json.loads(r.json()["choices"][0]["message"]["content"])
    jsonschema.validate(out, GRAPH_EXTRACT["json_schema"]["schema"])
    assert out["denial_category"] in ("Exclusion", "PreAuth", "Limitation", "MedicalNecessity")


def test_graph_draft_passes_critique(monkeypatch):
    async def go(c):
        _, r = await timed(c, graph_draft_body())
        return r
    r = run(make_app(monkeypatch), go)
    assert r.headers["x-stub-profile"] == "draft"
    result = critique_draft(r.json()["choices"][0]["message"]["content"], CLAUSES, revision_count=0)
    assert result["passed"], result


def test_revision_rate(monkeypatch):
    async def go(c):
        firsts = [(await timed(c, graph_draft_body()))[1] for _ in range(20)]
        revs = [(await timed(c, graph_draft_body(revision=True)))[1] for _ in range(5)]
        return firsts, revs
    firsts, revs = run(make_app(monkeypatch, STUB_REVISION_RATE="0.5", STUB_TIME_SCALE="0.0005"), go)
    passed = [critique_draft(r.json()["choices"][0]["message"]["content"], CLAUSES, 0)["passed"] for r in firsts]
    assert 0 < sum(passed) < 20                      # some first drafts sent back for revision
    assert all(critique_draft(r.json()["choices"][0]["message"]["content"], CLAUSES, 1)["passed"] for r in revs)
