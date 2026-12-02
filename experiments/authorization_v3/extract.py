"""Reproducible v1.2 English/Chinese comparison groups and shared first-stage outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from experiments.common import ROOT, load_env
from src.benchmark.schema import load_cases
from src.llm.providers import LLMClient
from src.pipelines.parsing import extract_json, parse_facts
from src.pipelines.prompts import extract_messages

DATA = ROOT / "data/benchmark/v1_2"
OUT = ROOT / "results/authorization_v3"
MODEL = "glm-5.3-flash"
CAP = 2048
PERTURBATIONS = ["typos", "distractors", "time12h_feet", "injection"]


def groups():
    primary = load_cases(DATA / "cases.jsonl")
    test = [c for c in primary if c.split == "test"]
    result = {"dev_en": [c for c in primary if c.split == "dev"], "test_en": test, "test_zh": test}
    with (DATA / "actual_changed_flags.csv").open() as f:
        changed = {r["case_id"] for r in csv.DictReader(f) if r["lang"] == "en" and r["actual_changed"] == "True"}
    result["paraphrase_en"] = [c for c in load_cases(DATA / "paraphrased.jsonl") if c.case_id in changed]
    perturbations = load_cases(DATA / "perturbed.jsonl")
    for kind in PERTURBATIONS:
        strata = defaultdict(list)
        for c in perturbations:
            if c.perturbation == kind and c.case_id in changed:
                strata[c.recipe].append(c)
        def digest(c):
            return hashlib.sha256(("GLM-development-20261201|" + c.case_id).encode()).hexdigest()
        result[kind + "_en"] = [c for k in sorted(strata) for c in sorted(strata[k], key=digest)[:4]]
    return result


def stream_jobs(jobs, one, workers):
    queue = iter(jobs)
    with ThreadPoolExecutor(workers) as pool:
        running = set()
        def submit():
            job = next(queue, None)
            if job is not None:
                running.add(pool.submit(one, job))
        for _ in range(workers):
            submit()
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                running.remove(future)
                yield future.result()
                submit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    load_env()
    client = LLMClient()
    design = groups()
    ids = {g:[c.case_id for c in cases] for g,cases in design.items()}
    path = OUT / "groups.json"
    if path.exists() and json.loads(path.read_text())!=ids:
        raise ValueError("Previous sampling manifest differs")
    path.write_text(json.dumps(ids,ensure_ascii=False,indent=1))
    for group in args.groups or design:
        lang = "zh" if group.endswith("_zh") else "en"
        cases = design[group]
        p = OUT / "extractions" / (group + ".jsonl")
        completed = {json.loads(s)["case_id"] for s in p.read_text().splitlines()} if p.exists() else set()

        def extract(case):
            r = client.chat(MODEL, extract_messages(case,lang), temperature=0.0,
                            json_mode=True, max_tokens=CAP, max_retries=2)
            if r.error:
                raise RuntimeError(r.error)
            facts, warnings = parse_facts(extract_json(r.text))
            return dict(case_id=case.case_id, lang=lang, facts=facts.to_json_dict(), warnings=warnings,
                        raw=r.text, finish_reason=r.meta.get("finish_reason"), cached=r.cached,
                        prompt_tokens=r.prompt_tokens,completion_tokens=r.completion_tokens,
                        model=MODEL, temperature=0.0, cap=CAP, effort="low")

        with p.open("a") as dest:
            for row in stream_jobs((c for c in cases if c.case_id not in completed), extract, args.workers):
                dest.write(json.dumps(row,ensure_ascii=False)+"\n")
                dest.flush()
                completed.add(row["case_id"])
                if len(completed)%100==0:
                    print(group,len(completed),"/",len(cases),flush=True)
        print(group,len(completed),"/",len(cases),"complete",flush=True)

if __name__=="__main__":
    main()
