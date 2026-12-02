"""Run predeclared comparisons using identical cases and the chosen development baseline."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
from itertools import chain
from experiments.authorization_v3.extract import OUT, MODEL, CAP, groups, stream_jobs
from experiments.authorization_v3.baseline import PromptCheckedBaseline
from experiments.repair_20261201.fair_baselines import FairBaseline
from experiments.common import load_env
from src.llm.providers import LLMClient
from src.pipelines.base import RunContext
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever


def stratified(cases, n):
    strata = defaultdict(list)
    for case in cases:
        strata[case.recipe].append(case)
    def rank(c):
        return hashlib.sha256(("baseline-20261201|"+c.case_id).encode()).hexdigest()
    return list(chain.from_iterable(sorted(strata[k],key=rank)[:n] for k in sorted(strata)))


def planned():
    return {group: cases if group in ("dev_en", "test_en") else stratified(cases, 4 if group in ("test_zh","paraphrase_en") else 1)
            for group,cases in groups().items()}


def run(cls, dest, group_names, workers):
    load_env()
    client = LLMClient()
    data = planned()
    dest.mkdir(parents=True,exist_ok=True)
    for group in group_names:
        lang=group.split("_")[-1]
        engine=RuleEngine()
        retriever=HybridRetriever(lang=lang,mode="bm25")
        ctx=RunContext(client=client,model=MODEL,engine=engine,retriever=retriever,lang=lang)
        fpath=dest/(group+".jsonl")
        done={json.loads(s)["case_id"] for s in fpath.read_text().splitlines()} if fpath.exists() else set()
        def one(c):
            r=cls(ctx,completion_cap=CAP).run(c)
            if r.get("error"):
                raise RuntimeError(r["error"])
            call,=r["llm_calls"]
            return {**{k:r.get(k) for k in ("case_id","decision","modification","cited_articles","violated_constraints","conditions","explanation","parse_ok","method","lang")},
                    "stats":{k:call.get(k) for k in ("prompt_tokens","completion_tokens","cached","finish_reason","latency_s","retries")},
                    "raw":call["response_text"]}
        with fpath.open("a") as f:
            for r in stream_jobs((c for c in data[group] if c.case_id not in done),one,workers):
                done.add(r["case_id"]);f.write(json.dumps(r,ensure_ascii=False,default=str)+"\n");f.flush()
                if len(done)%50==0:
                    print(cls.__name__,group,len(done),"/",len(data[group]),flush=True)
        print(cls.__name__,group,len(done),"/",len(data[group]),"complete",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--method",choices=["fair","checked"])
    ap.add_argument("--design-only",action="store_true");ap.add_argument("--dest",default="baselines")
    ap.add_argument("--groups",nargs="+",default=["test_en"]);ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    design = {g:[c.case_id for c in group] for g,group in planned().items()}
    manifest=OUT/"baseline_groups.json"
    if manifest.exists() and json.loads(manifest.read_text()) != design:
        raise ValueError("Frozen baseline design differs")
    manifest.write_text(json.dumps(design,indent=1))
    if not args.design_only:
        if args.method is None: ap.error("--method is required")
        run({"checked":PromptCheckedBaseline,"fair":FairBaseline}[args.method], OUT/args.dest, args.groups,args.workers)
