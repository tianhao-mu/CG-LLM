"""Replay frozen v1.2.1 application and limited-reader methods on the full bilingual test matrix."""
import argparse
import csv
import hashlib
import json
import threading
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from experiments.authorization_v3.ablate import Application, plain_engine
from experiments.authorization_v3.evaluate import records, save_csv, scored, summarize
from experiments.authorization_v3.extract import MODEL, CAP, stream_jobs
from experiments.common import ROOT, load_env
from src.benchmark.schema import load_cases
from src.llm.providers import LLMClient
from src.pipelines.conditional_authorization import fields_to_read
from src.pipelines.evidence_authorization import evidence_messages, resolve, scope_for
from src.pipelines.grounded_authorization import decide_from_facts
from src.pipelines.parsing import extract_json, parse_facts
from src.pipelines.policy_sensitive_authorization import policy_sensitive_fields
from src.pipelines.prompts import extract_messages
from src.pipelines.regex_extract import regex_extract
from src.policy.engine import RuleEngine

DATA = ROOT / 'data/benchmark/v1_2_1'
OUT = ROOT / 'results/full_evaluation/input_suite'
PRED = OUT / 'predictions'
ROUTES = {'source_review':scope_for,'conditional_authorization':fields_to_read,
          'policy_sensitive_authorization':policy_sensitive_fields}
METHODS = ['regex_engine','regex_grounded','no_grounding','grounded',*ROUTES]
BUDGET = 9_000_000

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def matrix():
    cases = [c for f in ('cases','paraphrased','perturbed') for c in load_cases(DATA / (f+'.jsonl')) if c.split=='test']
    clean = {c.case_id:c for c in cases if not c.parent_id}
    flags = {(r['case_id'],r['lang']):r['actual_changed']=='True' for r in csv.DictReader((DATA/'actual_changed_flags.csv').open())}
    manifest = []
    groups = defaultdict(list)
    for c in cases:
        parent = clean[c.parent_id] if c.parent_id else c
        for lang in ('en','zh'):
            group = (c.perturbation or 'clean') + '_' + lang
            changed = c.text(lang)!=parent.text(lang)
            if c.parent_id:
                assert flags[c.case_id,lang] == changed
            row = dict(group=group,case_id=c.case_id,parent_id=parent.case_id,lang=lang,
                       changed=changed,label_changed=c.gold.decision!=parent.gold.decision)
            manifest.append(row)
            groups[group].append((c,row))
    assert len({(m['group'],m['case_id']) for m in manifest})==len(manifest)==6802
    save_csv(OUT/'inventory.csv',manifest)
    return groups

class Metered(LLMClient):
    """Reserve a strict per-call byte upper bound; shared provider meter also stays active."""
    def __init__(self,workers):
        super().__init__()
        self.registry[MODEL]=replace(self.spec(MODEL),concurrency=workers)
        self.lock = threading.Lock()
        self.ledger = OUT/'api_ledger.jsonl'
        self.total = sum(x['tokens'] for x in records(self.ledger)) if self.ledger.exists() else 0
        self.reserved = 0
        self.requests = [threading.Lock() for _ in range(211)]
    def shared(self,messages,cap):
        key = digest(json.dumps([MODEL,cap,messages],sort_keys=True,ensure_ascii=False))
        with self.requests[int(key[:10],16)%len(self.requests)]:
            r = self.chat(MODEL,messages,temperature=0.0,json_mode=True,max_tokens=cap,max_retries=2)
            if r.error:
                raise RuntimeError(r.error)
        return r,key
    def _call(self,spec,messages,temperature,max_tokens,json_mode,thinking,seed,max_retries):
        reserve = len(json.dumps(messages,ensure_ascii=False).encode())+max_tokens+256
        with self.lock:
            if self.total+self.reserved+reserve>BUDGET:
                raise RuntimeError('Input suite exceeds per-task 9M token budget')
            self.reserved+=reserve
        try:
            r=super()._call(spec,messages,temperature,max_tokens,json_mode,thinking,seed,max_retries)
            row=dict(timestamp=time.time(),request=digest(json.dumps([MODEL,max_tokens,messages],sort_keys=True,ensure_ascii=False)),
                     cap=max_tokens,input_tokens=r.prompt_tokens,output_tokens=r.completion_tokens,
                     tokens=r.prompt_tokens+r.completion_tokens,error=r.error)
            with self.lock:
                self.total+=row['tokens']
                with self.ledger.open('a') as f:
                    f.write(json.dumps(row)+'\n')
            return r
        finally:
            with self.lock:
                self.reserved-=reserve

def run_group(group,members,client,workers):
    path=PRED/(group+'.jsonl')
    done={r['case_id'] for r in records(path)} if path.exists() else set()
    evaluator=RuleEngine()
    def infer(job):
        c,row=job
        lang=row['lang']
        app=Application(lang,c.text(lang),c.context)
        reply,key=client.shared(extract_messages(app,lang),CAP)
        facts,warnings=parse_facts(extract_json(reply.text))
        raw=facts.to_json_dict()
        regex=regex_extract(app.text(lang),lang)
        prior=decide_from_facts(app,facts,evaluator,lang)
        methods={'regex_engine':plain_engine(regex,app,evaluator),
                 'regex_grounded':decide_from_facts(app,regex,evaluator,lang),
                 'no_grounding':decide_from_facts(app,facts,evaluator,lang,grounding=False),
                 'grounded':prior}
        review={}
        routes={}
        for method,router in ROUTES.items():
            fields=tuple(router(app,facts,evaluator,prior,lang))
            if fields and fields not in review:
                r,k=client.shared(evidence_messages(app.text(lang),list(fields)),1024)
                review[fields]=(extract_json(r.text),k,r.cached)
            response=review.get(fields,(None,None,None))
            methods[method]=resolve(app,facts,evaluator,lang,prior,list(fields),response[0])
            routes[method]=dict(fields=list(fields),key=response[1])
        scores={}
        for name,pred in methods.items():
            score=scored(name,pred,c,evaluator,raw if not name.startswith('regex') else None)
            score.pop('grounding_trace',None)
            scores[name]=score
        return dict(**row,extract_key=key,extraction=raw,extract_warnings=warnings,
                    reviews=[dict(fields=list(k),answer=v[0],key=v[1]) for k,v in review.items()],
                    routes=routes,scores=scores)
    assert done.issubset({m['case_id'] for _,m in members})
    with path.open('a') as f:
        for r in stream_jobs((m for m in members if m[0].case_id not in done),infer,workers):
            f.write(json.dumps(r,ensure_ascii=False,default=str,separators=(',',':'))+'\n')
            f.flush()
            done.add(r['case_id'])
            if len(done)%100==0:
                print(group,len(done),'/',len(members),'billed',client.total,flush=True)
    assert len(done)==len(members)
    print(group,len(done),'complete, billed',client.total,flush=True)

def report(groups):
    results=[];paired=[];overlap=[]; counts=[]
    for group,members in groups.items():
        path=PRED/(group+'.jsonl')
        if not path.exists(): continue
        cases=records(path)
        assert len(cases)==len({r['case_id'] for r in cases})
        if len(cases)!=len(members): continue
        expected={m['case_id'] for _,m in members}
        assert expected=={r['case_id'] for r in cases}
        lang=members[0][1]['lang']
        cfile=PRED/('clean_'+lang+'.jsonl')
        parent={r['case_id']:r['scores'] for r in records(cfile)} if cfile.exists() else {}
        og='test_'+lang if group.startswith('clean_') else group
        historical=ROOT/'results/authorization_v3/policy_scan'/(og+'.jsonl')
        if historical.exists():
            old={r['case_id']:r['score'] for r in records(historical)}
            shared=[r for r in cases if r['case_id'] in old]
            overlap.append(dict(group=group,overlap=len(shared),decision_diffs=sum(r['scores']['policy_sensitive_authorization']['decision']!=old[r['case_id']]['decision'] for r in shared),
                                proposal_diffs=sum(r['scores']['policy_sensitive_authorization']['proposal']!=old[r['case_id']]['proposal'] for r in shared)))
        counts.append(dict(group=group,n=len(cases),changed=sum(r['changed'] for r in cases),
                           label_changed=sum(r['label_changed'] for r in cases)))
        for scope,subset in [('all',cases),('changed',[r for r in cases if r['changed']]),('identical',[r for r in cases if not r['changed'] and not group.startswith('clean_')])]:
            if not subset: continue
            for name in METHODS:
                scores=[r['scores'][name] for r in subset]
                metrics=summarize(scores)
                results.append(dict(group=group,scope=scope,second_reads=sum(bool(r['routes'].get(name,{}).get('fields')) for r in subset),**metrics))
                if group.startswith('clean_') or not parent:continue
                pairs=[(r['scores'][name],parent[r['parent_id']][name]) for r in subset]
                paired.append(dict(group=group,scope=scope,method=name,n=len(pairs),clean_correct=sum(b['correct'] for a,b in pairs),
                                   variant_correct=sum(a['correct'] for a,b in pairs),clean_only=sum(b['correct'] and not a['correct'] for a,b in pairs),
                                   variant_only=sum(a['correct'] and not b['correct'] for a,b in pairs),decision_changed=sum(a['decision']!=b['decision'] for a,b in pairs)))
    for file,rows in [('metrics',results),('paired_parent',paired),('historical_overlap',overlap),('completed',counts)]:
        save_csv(OUT/(file+'.csv'),rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=('run','report','inventory'),default='run')
    parser.add_argument('--groups',nargs='+')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    PRED.mkdir(parents=True,exist_ok=True)
    groups=matrix()
    if args.action=='run':
        load_env()
        client=Metered(args.workers)
        for group in args.groups or groups:
            run_group(group,groups[group],client,args.workers)
    if args.action!='inventory':report(groups)
