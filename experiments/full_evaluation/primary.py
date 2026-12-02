"""Run or replay the registered main comparisons on corrected test applications."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from experiments.authorization_v3.ablate import Application
from experiments.authorization_v3.evaluate import scored
from experiments.authorization_v3.extract import stream_jobs
from experiments.common import ROOT, load_env
from experiments.repair_20261201.fair_baselines import CappedReAct, FairBaseline, FairReAct
from experiments.repair_20261201.output_fixes import OutputTelemetry
from src.benchmark.schema import load_cases
from src.llm.providers import LLMClient, LLMResponse
from src.pipelines.base import RunContext
from src.pipelines.baselines import LLMDirect, LLMRag, RegexEngine, OracleEngine
from src.pipelines.policy_sensitive_authorization import PolicySensitiveAuthorization
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever

OUT = ROOT/'results/full_evaluation/primary'
DATA = ROOT/'data/benchmark/v1_2_1/cases.jsonl'
MODEL = 'glm-5.3-flash'

class Direct(OutputTelemetry, LLMDirect):
    pass

class Rag(OutputTelemetry, LLMRag):
    pass

class RulesOnly(FairBaseline):
    with_rag = False

class WideFinal(PolicySensitiveAuthorization):
    def llm(self, messages, **options):
        options['max_tokens'] = 6144
        return super().llm(messages, **options)

class CacheMiss(Exception):
    pass

class Replay(LLMClient):
    def _call(self,*args,**kwargs):
        raise CacheMiss

@dataclass(frozen=True)
class Protocol:
    label: str
    arm: str
    stride: int = 1
    repeat: int = 0
    temp: float = 0.0
    effort: bool = False
    model: str = MODEL
    cap: int = 2048

ARMS = dict(final=PolicySensitiveAuthorization, fair=FairBaseline, direct=Direct, rag=Rag,
            rules=RulesOnly, react=CappedReAct, react_policy=FairReAct, regex=RegexEngine, oracle=OracleEngine)
PROTOCOLS = [Protocol(arm+'_r0',arm,cap=1500 if arm in ('direct','rag','react') else 2048) for arm in ARMS if arm!='react_policy']
PROTOCOLS.append(Protocol('react_policy_check','react_policy',4))
for rep in (1,2):
    PROTOCOLS.extend(Protocol(arm+'_r'+str(rep),arm,repeat=rep) for arm in ('final','fair'))
for temp in (.7,1.0):
    PROTOCOLS.extend(Protocol(arm+'_t'+str(temp),arm,4,temp=temp) for arm in ('final','fair'))
PROTOCOLS.extend(Protocol(arm+'_high_control',arm,8,cap=6144) for arm in ('final','fair'))
PROTOCOLS.extend(Protocol(arm+'_high',arm,8,effort=True,cap=6144) for arm in ('final','fair'))
PROTOCOLS.extend(Protocol(arm+'_glm4',arm,4,model='glm-4-flash') for arm in ('final','fair'))

def execute(args):
    OUT.mkdir(parents=True,exist_ok=True)
    load_env()
    client = Replay() if args.mode=='replay' else LLMClient()
    if args.concurrency:
        client.spec(MODEL).concurrency=args.concurrency
    engine = RuleEngine()
    retriever = HybridRetriever(lang='en',mode='bm25')
    cases=load_cases(DATA,split='test')
    assert len(cases)==624
    for p in PROTOCOLS:
        if args.groups and p.label not in args.groups:
            continue
        ctx=RunContext(client=client,model=p.model,temperature=p.temp,lang='en',thinking=p.effort,
                       engine=engine,retriever=retriever)
        cls=WideFinal if p.arm=='final' and p.cap==6144 else ARMS[p.arm]
        path=OUT/(p.label+'.jsonl')
        done=set()
        if path.exists():
            done={json.loads(line)['score']['case_id'] for line in path.open() if line.strip()}
        selected=cases[::p.stride]
        stats=Counter()
        def one(case):
            method=cls(ctx,completion_cap=p.cap)
            # The optional baseline check uses reference facts only in offline scoring.
            method.check_modification=lambda *_args: None
            app=case if p.arm=='oracle' else Application('en',case.text('en'),case.context)
            try:
                result=method.decide(app,p.repeat)
            except CacheMiss:
                return None
            failures=[c['error'] for c in method._calls if c.get('error')]
            if failures:
                raise RuntimeError(f'{p.label} {case.case_id}: {failures[0]}')
            for c in method._calls:
                c.pop('reasoning',None)
            record=scored(p.arm,result,case,engine)
            return dict(protocol=p.label,model=p.model,temperature=p.temp,repeat=p.repeat,
                        effort='high' if p.effort else 'low',score=record,calls=method._calls,
                        response={k:result[k] for k in ('decision','facts','modification','conditions','explanation','confidence','trace') if k in result})
        with path.open('a') as dest:
            for record in stream_jobs([c for c in selected if c.case_id not in done],one,args.workers):
                if record is None:
                    stats['missing']+=1
                    continue
                dest.write(json.dumps(record,ensure_ascii=False,default=str)+'\n')
                dest.flush()
                stats['written']+=1
                if (stats['written']+len(done))%75==0 and args.mode!='replay':
                    print(p.label,stats['written']+len(done),'/',len(selected),flush=True)
        print(p.label,len(done)+stats['written'],'/',len(selected),'complete',dict(stats),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['replay','run'],default='replay')
    ap.add_argument('--groups',nargs='+')
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--concurrency',type=int,default=None,help='Worker slots reassigned from completed suites')
    execute(ap.parse_args())
