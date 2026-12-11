#!/usr/bin/env python3
"""Inference scale-out probe: the run_concurrency.py sweep spread over several llama.cpp servers.

Request i of each burst goes to server i mod K (K = number of --base URLs), so with two
servers a 4-user burst puts 2 requests on each. Prompts, output cap, rounds, warm-up and
cool-down match run_concurrency.py, so the results are comparable with the one-server
baseline (bench_concurrency_c16384.json).

    python3 run_scaleout.py \
        --base http://10.4.36.58:30000 http://10.4.36.XX:30000 \
        --model "bartowski/Meta-Llama-3-8B-Instruct-GGUF:Q4_K_M" \
        --mpstat-ssh exouser@10.4.36.58 exouser@10.4.36.XX --yes

--mpstat-ssh is optional: one ssh target per --base, in the same order. For each burst the
script runs `mpstat 1` on each server over ssh and saves the per-second CPU lines in the
output JSON (needs key-based ssh and the sysstat package on the servers).

Writes bench_scaleout.json after every burst and prints a comparison with the one-server
baseline and the prediction.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from run_benchmark import one_call, pct
from run_concurrency import DRAFT_CAP, context_check, summarize

PREDICTION = {1: {"p50": 31.4, "per_min": 1.91},    # 1 user: one server busy, no change
              2: {"p50": 31.4, "per_min": 3.82},    # 1 request per server = 1-user case on each
              4: {"p50": 50.3, "per_min": 4.76}}    # 2 per server = measured 2-user case on each


def start_mpstat(targets):
    procs = []
    for t in targets:
        procs.append(subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", t, "LC_ALL=C mpstat 1"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    return procs


def stop_mpstat(procs, targets):
    out = {}
    for t, p in zip(targets, procs):
        p.terminate()
        try:
            text, _ = p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            text, _ = p.communicate()
        lines = text.splitlines()
        idle = []
        for ln in lines:
            f = ln.split()
            if len(f) > 3 and "all" in f and f[-1].replace(".", "", 1).isdigit():
                idle.append(float(f[-1]))
        out[t] = {"lines": lines, "mean_busy_pct": round(100 - statistics.mean(idle), 1) if idle else None}
    return out


def run_burst(bases, model, prompts, n, rounds, cursor):
    reqs, t0 = [], time.perf_counter()
    for r in range(rounds):
        with ThreadPoolExecutor(n) as ex:
            futs = []
            for i in range(n):
                base = bases[i % len(bases)]
                futs.append((base, ex.submit(one_call, base, model,
                                             prompts[(cursor + r * n + i) % len(prompts)], DRAFT_CAP)))
            for i, (base, f) in enumerate(futs):
                res = f.result()
                res["round"], res["idx"], res["server"] = r, i, base
                reqs.append(res)
    return reqs, time.perf_counter() - t0


def per_server(reqs):
    out = {}
    for base in sorted({r["server"] for r in reqs}):
        ok = [r for r in reqs if r["server"] == base and r["ok"]]
        if not ok:
            out[base] = {"ok": 0}
            continue
        med = lambda k: round(statistics.median(r[k] for r in ok if r.get(k) is not None), 1)
        out[base] = {"ok": len(ok), "p50_wall": round(pct([r["wall"] for r in ok], .5), 1),
                     "prefill_ms": med("prefill_ms"), "decode_ms": med("decode_ms"),
                     "decode_tps": med("decode_tps")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True, help="one URL per server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default="bench_prompts.json")
    ap.add_argument("--users", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--slow-factor", type=float, default=2.0)
    ap.add_argument("--cooldown", type=int, default=10)
    ap.add_argument("--mpstat-ssh", nargs="*", default=[], help="ssh target per --base, same order")
    ap.add_argument("--baseline", default="bench_concurrency_c16384.json")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--out", default="bench_scaleout.json")
    a = ap.parse_args()
    bases = [b.rstrip("/") for b in a.base]
    if a.mpstat_ssh and len(a.mpstat_ssh) != len(bases):
        sys.exit("--mpstat-ssh needs one target per --base, in the same order.")
    if max(a.users) > 4:
        sys.exit("Refusing to go above 4 users.")
    users = sorted(set(a.users))
    prompts = json.load(open(a.prompts))["draft"]

    out = {"servers": bases, "draft_cap": DRAFT_CAP, "rounds": a.rounds, "context": {}, "bursts": []}
    for b in bases:                       # per-server context check (each server gets ceil(n/K) at once)
        print("\n--- %s ---" % b)
        out["context"][b] = context_check(b, prompts, sorted({-(-n // len(bases)) for n in users}), a.yes)

    print("warm-up on every server (not recorded)...")
    for b in bases:
        one_call(b, a.model, prompts[0], 50)

    baseline_p50, expected_in, cursor = None, None, 0
    for n in users:
        print("burst: %d simultaneous over %d servers x %d rounds..." % (n, len(bases), a.rounds))
        procs = start_mpstat(a.mpstat_ssh) if a.mpstat_ssh else []
        reqs, elapsed = run_burst(bases, a.model, prompts, n, a.rounds, cursor)
        cpu = stop_mpstat(procs, a.mpstat_ssh) if procs else None
        cursor += n * a.rounds
        if n == 1:
            good = [r for r in reqs if r["ok"]]
            if len(good) != len(reqs):
                out["bursts"].append({"users": 1, "requests": reqs})
                json.dump(out, open(a.out, "w"), indent=1)
                sys.exit("1-user baseline had failed calls; fix that first.")
            baseline_p50 = pct([r["wall"] for r in good], .5)
            expected_in = statistics.median(r["in_tokens"] for r in good)
        s = summarize(n, reqs, elapsed, baseline_p50, expected_in, a.slow_factor)
        s["per_server"] = per_server(reqs)
        s["mpstat"] = cpu
        s["requests"] = reqs
        out["bursts"].append(s)
        json.dump(out, open(a.out, "w"), indent=1)
        if n != users[-1] and a.cooldown:
            time.sleep(a.cooldown)

    base1 = {}
    if os.path.exists(a.baseline):
        base1 = {b["users"]: b for b in json.load(open(a.baseline))["bursts"]}
    ref = (base1.get(1) or {}).get("p50") or baseline_p50

    print("\n%-6s | %-22s | %-22s | %-22s" % ("users", "1 server: p50 / per-min", "predicted", "%d servers: p50 / per-min" % len(bases)))
    for s in out["bursts"]:
        n, b1, pr = s["users"], base1.get(s["users"], {}), PREDICTION.get(s["users"], {})
        f = lambda p, m: "%5s s (%4sx) / %5s" % (p, round(p / ref, 2) if p and ref else "-", m)
        print("%-6d | %-22s | %-22s | %-22s" % (
            n, f(b1.get("p50"), b1.get("draft_calls_per_min")), f(pr.get("p50"), pr.get("per_min")),
            f(s["p50"], s["draft_calls_per_min"])))
    print("\nper server (median prefill ms / decode ms / decode tok/s; CPU busy %):")
    for s in out["bursts"]:
        for b, v in s["per_server"].items():
            busy = ""
            if s["mpstat"]:
                t = a.mpstat_ssh[bases.index(b)]
                busy = "  cpu %s%%" % s["mpstat"][t]["mean_busy_pct"]
            print("  %d users  %-28s ok=%s p50=%s prefill=%s decode=%s tps=%s%s" % (
                s["users"], b, v.get("ok"), v.get("p50_wall"), v.get("prefill_ms"),
                v.get("decode_ms"), v.get("decode_tps"), busy))
        if s["errors"]:
            print("  %d users: %d errors, first: %s" % (s["users"], s["errors"], s["first_error"]))
    print("\nWrote", a.out)


if __name__ == "__main__":
    main()
