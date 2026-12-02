"""Prospective development comparison of two prompt-only baselines; never loads test cases for scoring."""
import csv
import hashlib
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from collections import Counter

from experiments.common import ROOT, load_env
from experiments.glm_framework_pilot_20261201.modifications import check
from experiments.authorization_v3.baseline import PromptCheckedBaseline
from experiments.repair_20261201.output_fixes import completed
from src.benchmark.schema import load_cases
from src.llm.providers import LLMClient
from src.pipelines.base import RunContext
from src.pipelines.baselines import parse_decision_output
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever

OUTPUT = ROOT / "results/authorization_v3/baseline_dev"
DATA = ROOT / "data/benchmark/v1_2/cases.jsonl"
PILOT = ROOT / "results/glm_framework_pilot_20261201/cases.jsonl"
MODEL = "glm-5.3-flash"
LIMIT = 1_300_000

def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l] if p.exists() else []

def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2,default=str))

def metrics(recs, golds, engine):
    ranks={"APPROVE":2,"MODIFY":1,"REJECT":0}
    risks = [c for c in golds if c.gold.decision in ("MODIFY","REJECT")]
    autos = [c for c in golds if c.gold.decision in ranks]
    geometries = [c for c in golds if c.gold.modification is not None]
    checked = [check(c, recs[c.case_id].get("decision"), recs[c.case_id].get("modification"),engine) for c in geometries]
    return dict(n=len(golds), correct=sum(recs[c.case_id].get("decision")==c.gold.decision for c in golds),
        unsafe=sum(ranks.get(recs[c.case_id].get("decision"),-1)>ranks[c.gold.decision] for c in risks),
        risk_denominator=len(risks),automatic=sum(recs[c.case_id].get("decision") in ranks for c in autos),
        automatic_denominator=len(autos),n_geometric=len(geometries),returned=sum(r['returned'] for r in checked),
        executable=sum(r['executable'] for r in checked))

def main():
    load_env()
    cases=load_cases(DATA, split="dev")
    assert len({c.case_id for c in cases})==len(cases)==156
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol=OUTPUT/'protocol.json'
    if not protocol.exists():
        save(protocol,dict(dataset_hash=hashlib.sha256(DATA.read_bytes()).hexdigest(),
            baseline_hash=hashlib.sha256((ROOT/'experiments/authorization_v3/baseline.py').read_bytes()).hexdigest(),
            frozen=datetime.now(timezone.utc).isoformat(), model=MODEL, cap=2048,lang="en",temperature=0,
            selection="UPR numerator no higher, executable alternatives no fewer, at most one fewer correct decision, plus strict gain in at least one of these three. Otherwise report both and retain original.",
            local_meter_limit=LIMIT))
    engine=RuleEngine()
    client=LLMClient()
    rc=RunContext(client=client,model=MODEL,engine=engine,retriever=HybridRetriever(lang="en",mode="bm25"))
    dest=OUTPUT/'cases.jsonl'
    previous=rows(dest)
    latest={r['case_id']:r for r in previous if not r['error']}
    used=sum(r['prompt_tokens']+r['completion_tokens'] for r in previous for c in r['llm_calls'] if not c['cached'])
    def one(c):
        return PromptCheckedBaseline(rc,completion_cap=2048).run(c, repeat=0)
    pending_iter=iter(c for c in cases if c.case_id not in latest)
    with dest.open('a',encoding='utf-8') as stream, ThreadPoolExecutor(3) as pool:
        inflight={}
        def submit():
            c=next(pending_iter,None)
            if c is None:
                return
            if used+(len(inflight)+1)*13000 >= LIMIT:
                raise RuntimeError("Reserved per-task limit reached")
            inflight[pool.submit(one,c)] = c.case_id
        for _ in range(3):
            submit()
        while inflight:
            done,_=wait(inflight,return_when=FIRST_COMPLETED)
            for f in done:
                del inflight[f]
                rec=f.result()
                stream.write(json.dumps(rec,ensure_ascii=False,default=str)+'\n')
                stream.flush()
                if rec['error']:
                    raise RuntimeError(rec['error'])
                used+=sum(c['prompt_tokens']+c['completion_tokens'] for c in rec['llm_calls'] if not c['cached'])
                latest[rec['case_id']]=rec
                if len(latest)%20==0:
                    print(len(latest),'of 156',used,'tokens',flush=True)
                submit()
    if len(latest)!=156:
        raise RuntimeError("Incomplete or duplicate cases")
    prior={r['case_id']:parse_decision_output(r['calls']['baseline']['raw_text']) for r in rows(PILOT)}
    before,after=metrics(prior,cases,engine),metrics(latest,cases,engine)
    e, u, a = 'executable','unsafe','correct'
    qualify=after[u]<=before[u] and after[e]>=before[e] and after[a]>=before[a]-1
    gain=after[u]<before[u] or after[e]>before[e] or after[a]>before[a]
    chosen='PromptCheckedBaseline' if qualify and gain else 'FairBaseline'
    changes = []
    for case in cases:
        o,n = prior[case.case_id],latest[case.case_id]
        vo=vn=None
        if case.gold.modification:
            vo=check(case,o['decision'],o.get("modification"),engine)['executable']
            vn=check(case,n['decision'],n.get("modification"),engine)['executable']
        if o['decision']!=n['decision'] or vo!=vn:
            changes.append(dict(case_id=case.case_id,ref=case.gold.decision,old=o['decision'],new=n['decision'],old_executable=vo,new_executable=vn))
    save(OUTPUT/'changes.json',changes)
    summary=dict(old=before,new=after,selected=chosen,logical_tokens=dict(input=sum(r['prompt_tokens'] for r in latest.values()),output=sum(r['completion_tokens'] for r in latest.values())),new_successful_tokens=used,
        normalized_finish_reasons=dict(Counter(c['finish_reason'] for r in latest.values() for c in r['llm_calls'])),
        client_usage=client.usage_summary())
    save(OUTPUT/'summary.json', summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
