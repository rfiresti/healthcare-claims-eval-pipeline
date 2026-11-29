## Calibrated inference stub (`src/stub/`)

This is an OpenAI-compatible server that responds the way the VM 5 llama.cpp endpoint does, timing included, but runs no model. The scale-out experiments point the workers at it, so the queue and the Celery workers are the bottleneck instead of the CPU model. It is calibrated to the `-c 16384` runs in `docs/week4_inference_latency.md`.

**Endpoints:**
- `POST /v1/chat/completions` returns the llama.cpp response shape, including `usage`, `timings` and `finish_reason`. Streaming is supported.
- `GET /health`
- `GET /v1/models`
- `POST /tokenize`, `GET /props` and `GET /slots`, which `run_concurrency.py` reads.

**Latency model:** `wall = input_tokens / 155 + output_tokens / 17`.
- Input tokens are estimated as message characters ÷ 5.1. That ratio was measured on `bench_prompts.json` against the server's `prompt_tokens`; the generic 4 characters per token overestimates these prompts by about 25%.
- The profile sets the output tokens:
  - A JSON schema in `response_format` means **extraction** (73 tokens).
  - Otherwise `max_tokens` ≤ 200 means **critique** (100 tokens), and anything above means **draft** (350 tokens).
- Each response carries an `X-Stub-Profile` header showing which profile it used.

### Run

```bash
pip install -r src/stub/requirements.txt
STUB_MODE=low  uvicorn stub_server:app --app-dir src/stub --host 0.0.0.0 --port 8090 --workers 1
STUB_MODE=high STUB_SLOTS=48 uvicorn stub_server:app --app-dir src/stub --host 0.0.0.0 --port 8090 --workers 1

# Docker, host networking like the llama container
docker build -f docker/Dockerfile.stub -t icae-stub .
docker run -d --name icae-stub --network host --restart unless-stopped -e STUB_MODE=low icae-stub
```

Always run **one** uvicorn worker, because the slots and the queue live in process memory.

Pointing clients at the stub:
- The Path A graph (`extract.py`, `draft_critique.py`) uses `LLM_CHAT_URL=http://<host>:8090/v1/chat/completions`.
- The benchmark scripts use `--base http://<host>:8090`, and `eval_grounding.py` uses `LLM_URL=http://<host>:8090`.

How the stub answers the Path A graph:
- Extraction returns a fixed object that validates against `EXTRACT_SCHEMA`, with `denial_category` set to `Exclusion`.
- Drafts cite the first retrieved clause ID, so the rule-based critique passes and each run makes one draft call. Set `STUB_REVISION_RATE` (0 to 1) to send that share of first drafts back for one revision. A revision always cites.

**Timeouts under load:** `extract()` and `draft_appeal()` time out after 90 s. In low mode a draft takes about 89 s with 4 running at once, and a request waiting for a slot waits longer. So with 3 workers (up to 12 LLM calls, 4 per process through `LLM_SEMAPHORE`), low-mode runs will hit that timeout. The real VM 5 would behave the same way.

Tests (no VM or database needed, about 25 s): `pytest -v tests/test_stub_server.py`

### Modes

| Mode | Slots | Behaviour |
| --- | --- | --- |
| `low` (CPU tier) | 4 (`STUB_SLOTS`) | With n requests running, each runs at 1/f(n) of full speed: f = 1.0, 1.6, 2.8 for 1, 2, 4 users (2.2 interpolated for 3). The factor is recalculated as requests start and finish. A 5th request waits for a free slot. |
| `high` | `STUB_SLOTS` (default 32) | No slowdown. Set it above what 3 workers can demand (3 × Celery concurrency). |

Other settings:
- Rates and token counts: `STUB_PREFILL_TPS` (155), `STUB_DECODE_TPS` (17), `STUB_CHARS_PER_TOKEN` (5.1), `STUB_OUT_EXTRACTION` / `_CRITIQUE` / `_DRAFT` (73 / 100 / 350), `STUB_CRITIQUE_MAX_TOKENS` (200)
- Slowdown and jitter: `STUB_SLOWDOWN` (`1:1.0,2:1.6,4:2.8`), `STUB_JITTER` (0.02, i.e. ±2%), `STUB_SEED` (516)
- Path A drafts: `STUB_REVISION_RATE` (0)
- Testing only: `STUB_TIME_SCALE` (1.0; use a value below 1 only in tests)

### Calibration (low-capacity mode against VM 5 at `-c 16384`)

These runs use the same scripts and prompts as the real benchmark, from `benchmarks/inference_latency/`. Raw output is in `benchmarks/stub_calibration/`.

| Run | Real p50 (s) | Stub p50 (s) | Difference |
| --- | --- | --- | --- |
| Extraction, 1 user | 9.2 | 9.5 | +3.3% |
| Draft, 1 user | 31.2 | 31.9 | +2.2% |
| Critique, 1 user | 20.0 | 19.8 | -1.0% |
| Draft, 1 user (concurrency run) | 31.4 | 31.7 | +1.0% |
| Draft, 2 users | 50.3 | 51.1 | +1.6% |
| Draft, 4 users | 88.2 | 89.1 | +1.0% |

Target: every stub p50 within 10% of the real value. Result: all within 3.3% (stub runs Nov 28, 2026). Draft throughput: 1.90 / 2.34 / 2.68 calls/min at 1 / 2 / 4 users (real: 1.91 / 2.38 / 2.73). The slowest 4-user draft took 90.3 s, just over the 90 s client timeout in `extract.py` and `draft_critique.py`. The stub also returned 20 of 20 extraction replies that parsed as JSON with all required keys.

Known differences:
- The reference prompt (30 tokens) runs at the flat 17 tokens/s, against 13.5 tokens/s on the real server, so it is about 1 s faster.
- If a client disconnects, its request keeps its slot until the simulated time runs out.
