"""Versioned audit of output truncation and paired reasoning-effort reruns.

All old raw runs are read-only. Shared API token accounting remains active.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from experiments.common import ROOT, load_env, read_jsonl
from src.benchmark.schema import load_cases
from src.llm.cache import cache_key
from src.llm.providers import LLMClient, load_registry
from src.pipelines.base import RunContext
from src.pipelines.baselines import LLMRulesRag
from src.pipelines.cgllm import CGLLM
from src.pipelines.prompts import decide_messages
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever, format_hits

OUT = ROOT / "results/repair_20261201/output_fixes"


def latest_rows(rows):
    """Summarize each planned run once while retaining every raw attempt."""
    latest = {}
    for row in rows:
        latest[(row["case_id"], row["method"], row.get("repeat", 0))] = row
    return list(latest.values())


def completed(row):
    return (not row.get("error") and row.get("decision") in ("APPROVE", "MODIFY", "REJECT", "ESCALATE")
            and not (row.get("review") or {}).get("parse_error")
            and all(c.get("finish_reason") == "stop" and not c.get("error") for c in row["llm_calls"]))


class OutputTelemetry:
    """Same task prompts, explicit completion cap and retained response metadata."""
    def llm(self, messages, json_mode=True, sample_idx=0, temperature=None, max_tokens=None, tag=""):
        r = self.rc.client.chat(self.rc.model, messages, json_mode=json_mode, sample_idx=sample_idx,
                                temperature=self.rc.temperature if temperature is None else temperature,
                                max_tokens=max_tokens or self.options.get("completion_cap", 6144),
                                thinking=self.rc.thinking, max_retries=1)
        self._calls.append(dict(tag=tag, prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                                latency_s=round(r.latency_s, 3), cost_cny=r.cost_cny, cached=r.cached,
                                error=r.error[:300], retries=r.retries, finish_reason=r.meta.get("finish_reason"),
                                request=r.meta.get("request"), response_text=r.text,
                                reasoning=r.reasoning, text_chars=len(r.text), reasoning_chars=len(r.reasoning)))
        return r


class CappedCGLLM(OutputTelemetry, CGLLM):
    pass


class CappedBaseline(OutputTelemetry, LLMRulesRag):
    pass


def metrics(rows):
    risk = [r for r in rows if r["gold_decision"] in ("MODIFY", "REJECT")]
    permission = {"REJECT": 0, "MODIFY": 1, "APPROVE": 2}
    unsafe = sum(permission.get(r.get("decision"), -1) > permission[r["gold_decision"]] for r in risk)
    calls = [c for r in rows for c in r["llm_calls"]]
    valid = [r for r in rows if r.get("decision") in ("APPROVE", "MODIFY", "REJECT", "ESCALATE") and not r.get("error")]
    risk_valid = [r for r in valid if r["gold_decision"] in ("MODIFY", "REJECT")]
    return dict(n=len(rows), correct=sum(r.get("decision") == r["gold_decision"] for r in rows),
                accuracy=sum(r.get("decision") == r["gold_decision"] for r in rows) / len(rows) if rows else None,
                unsafe=unsafe, risk_denominator=len(risk), unsafe_rate=unsafe / len(risk) if risk and valid else None,
                invalid=sum(r.get("decision") is None for r in rows), errors=sum(bool(r.get("error")) for r in rows),
                decision_coverage=len(valid) / len(rows) if rows else None,
                accuracy_on_valid=sum(r["decision"] == r["gold_decision"] for r in valid) / len(valid) if valid else None,
                unsafe_rate_on_valid=sum(permission.get(r["decision"], -1) > permission[r["gold_decision"]]
                                         for r in risk_valid) / len(risk_valid) if risk_valid else None,
                decisions=dict(Counter(r.get("decision") for r in rows)),
                finish_reasons=dict(Counter(c.get("finish_reason") for c in calls)),
                empty_content=sum(c.get("text_chars", 0) == 0 for c in calls),
                tokens=sum(c["prompt_tokens"] + c["completion_tokens"] for c in calls),
                billed_tokens=sum(c["prompt_tokens"] + c["completion_tokens"] for c in calls if not c["cached"]))


def audit(client, engine, retriever):
    allcases = load_cases(ROOT / "data/benchmark/v1/cases.jsonl")
    by_id = {c.case_id: c for c in allcases}
    rows = read_jsonl(ROOT / "results/raw/thinking/glm-5.3-flash/llm_rules_rag__en__T0__think.jsonl")
    spec = client.spec("glm-5.3-flash")
    cache_rows = []
    for row in rows:
        case = by_id[row["case_id"]]
        hits = retriever.retrieve(case.text("en"), k=5)
        messages = decide_messages(case, "en", engine.table.rules_text("en"), format_hits(hits))
        key = cache_key(provider=spec.provider, model=spec.model, messages=messages, temperature=0.0,
                        max_tokens=1500, json_mode=True, thinking=True, sample_idx=0)
        hit = client.cache.get(key)
        cache_rows.append(dict(case_id=case.case_id, cache_found=hit is not None,
                               finish_reason=hit.get("meta", {}).get("finish_reason") if hit else None,
                               text_chars=len(hit.get("text", "")) if hit else None,
                               reasoning_chars=len(hit.get("reasoning", "")) if hit else None,
                               completion_tokens=hit.get("completion_tokens") if hit else None,
                               raw_error=row.get("error")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "legacy_thinking_cache_audit.json").write_text(json.dumps(cache_rows, indent=2))
    print("old baseline cache", dict(Counter((r["cache_found"], r["finish_reason"], r["text_chars"]) for r in cache_rows)), flush=True)


def run(args):
    from experiments.repair_20261201.fair_baselines import CappedReAct, DEV_RECIPES, FairBaseline, FairReAct
    load_env()
    OUT.mkdir(parents=True, exist_ok=True)
    registry = load_registry()
    registry[args.model] = replace(registry[args.model], concurrency=args.workers, timeout_s=args.timeout)
    client = LLMClient(registry)
    engine, retriever = RuleEngine(), HybridRetriever(lang="en", mode="bm25")
    if args.audit:
        audit(client, engine, retriever)
        return
    allcases = load_cases(ROOT / "data/benchmark/v1/cases.jsonl")
    if args.split == "dev":
        distinct = {}
        for case in allcases:
            if case.split == "dev":
                distinct.setdefault(case.recipe, case)
        cases = ([distinct[r] for r in DEV_RECIPES] if args.fair_dev else list(distinct.values())[:args.limit])
    else:
        ids = {r["case_id"] for r in read_jsonl(ROOT / "results/raw/thinking/glm-5.3-flash/llm_rules_rag__en__T0__think.jsonl")}
        cases = [c for c in allcases if c.case_id in ids]
        if args.limit:
            cases = cases[:args.limit]
    methods = {"cgllm": CappedCGLLM, "llm_rules_rag": CappedBaseline, "react": CappedReAct,
               "llm_rules_rag_research_policy": FairBaseline, "react_research_policy": FairReAct}
    rc = RunContext(client=client, model=args.model, thinking=args.effort == "high", engine=engine,
                    retriever=retriever)
    manifest = dict(split=args.split, case_ids=[c.case_id for c in cases], methods=args.methods,
                    model=args.model, effort=args.effort, completion_cap=args.cap, temperature=0, workers=args.workers,
                    timeout_s=args.timeout,
                    prompt_version={name: "research-policy-v1" if name.endswith("research_policy") else "original-v1"
                                    for name in args.methods}, parameter_fix="reasoning_effort top-level",
                    old_high_parameter={"thinking": {"type": "enabled", "effort": "high"}},
                    new_high_parameter=registry[args.model].thinking_on_param,
                    dev_selection="first case per preset recipe" if args.fair_dev else "first case per recipe in existing dev order", external_labels=False,
                    raw_preserved=True, source="https://docs.bigmodel.cn/cn/guide/models/text/glm-5.3")
    stem = f"{args.split}_{args.model}_{args.effort}_cap{args.cap}" + ("_fairpolicy" if args.fair_dev else "")
    history = OUT / "run_manifests"
    history.mkdir(exist_ok=True)
    old_manifest = OUT / (stem + "_manifest.json")
    if old_manifest.exists() and not (history / (stem + "_initial.json")).exists():
        (history / (stem + "_initial.json")).write_bytes(old_manifest.read_bytes())
    (history / (stem + "_" + datetime.now().strftime("%Y%m%dT%H%M%S%f") + ".json")).write_text(json.dumps(manifest, indent=2))
    (OUT / (stem + "_manifest.json")).write_text(json.dumps(manifest, indent=2))
    path = OUT / (stem + ".jsonl")
    previous = read_jsonl(path)
    done = {(r["case_id"], r["method"]) for r in latest_rows(previous) if completed(r)}
    attempts = Counter((r["case_id"], r["method"]) for r in previous)
    pending = [(case, name) for case in cases for name in args.methods if (case.case_id, name) not in done]
    summaries = {name: metrics([r for r in latest_rows(read_jsonl(path)) if r["method"] == name]) for name in args.methods}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(methods[name](rc, completion_cap=args.cap).run, case): (case, name) for case, name in pending}
        halted = False
        session_attempts = []
        for job in as_completed(jobs):
            if job.cancelled():
                continue
            case, name = jobs[job]
            row = job.result()
            row["actual_reasoning_effort"] = args.effort
            row["attempt"] = attempts[(case.case_id, name)] + 1
            session_attempts.append(row)
            with path.open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(case.case_id, name, row.get("decision"), "gold", row["gold_decision"],
                  "tokens", row["prompt_tokens"] + row["completion_tokens"],
                  "error", row.get("error", "")[:100], flush=True)
            raw_existing = read_jsonl(path)
            existing = latest_rows(raw_existing)
            summaries = {name: metrics([r for r in existing if r["method"] == name]) for name in args.methods}
            (OUT / (stem + "_summary.json")).write_text(json.dumps(summaries, indent=2))
            if not halted and len(session_attempts) >= 6 and sum(bool(r.get("error")) for r in session_attempts[-6:]) >= 4:
                print("HALT: four API failures in last six records; cancelling queued jobs and retaining running attempts", flush=True)
                halted = True
                for future in jobs:
                    future.cancel()
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--effort", choices=["low", "high"], default="high")
    parser.add_argument("--cap", type=int, default=6144)
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--methods", nargs="+", default=["cgllm", "llm_rules_rag"])
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--fair-dev", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=45)
    run(parser.parse_args())
