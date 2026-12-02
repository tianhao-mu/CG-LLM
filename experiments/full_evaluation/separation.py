"""Counterfactual initial separation check, holding the final interpreted application fixed."""
import json
from collections import Counter
from experiments.authorization_v3.ablate import Application
from experiments.authorization_v3.evaluate import records, scored, summarize, save_csv
from experiments.authorization_v3.extract import stream_jobs
from experiments.common import load_env
from experiments.full_evaluation.primary import DATA, OUT, MODEL
from experiments.repair_20261201.output_fixes import OutputTelemetry
from src.airspace.separation import SeparationReport
from src.benchmark.schema import load_cases
from src.llm.providers import LLMClient
from src.pipelines.base import RunContext, engine_label
from src.pipelines.cgllm import CGLLM
from src.pipelines.parsing import extract_json
from src.policy.engine import RuleEngine
from src.policy.facts import RequestFacts

class SeparationReader(OutputTelemetry, CGLLM):
    pass

def main():
    load_env()
    client=LLMClient()
    engine=RuleEngine()
    ctx=RunContext(client=client,model=MODEL,engine=engine)
    cases=load_cases(DATA,split='test')
    originals={r['score']['case_id']:r for r in records(OUT/'final_r0.jsonl')}
    dest=OUT.parent/'separation'
    dest.mkdir(exist_ok=True)
    path=dest/'cases.jsonl'
    existing=records(path) if path.exists() else []
    done={r['score']['case_id'] for r in existing}
    def one(c):
        base=originals[c.case_id]
        previous=base['response']
        facts=RequestFacts.model_validate(previous['facts'])
        out=dict(previous,cited_articles=base['score']['returned_articles'],violated_constraints=base['score']['returned_triggers'])
        checked, expected_severity, predicted_severity=False,None,None
        metadata=[]
        same_control=None
        if c.context.approved_ops and previous['decision']!='ESCALATE':
            control=engine.evaluate(facts,c.context)
            if engine_label(control.decision)!=previous['decision'] or control.modification!=previous['modification']:
                raise ValueError(f'{c.case_id}: frozen facts do not reproduce original plan/decision')
            visible=Application('en',c.text('en'),c.context)
            reader=SeparationReader(ctx,completion_cap=2048)
            alt=reader.llm_separation(visible,facts)
            metadata=reader._calls
            if any(r['error'] for r in metadata):
                raise RuntimeError(metadata[0]['error'])
            for r in metadata:r.pop('reasoning',None)
            checked=True
            expected_severity=control.separation['max_severity']
            valid=extract_json(metadata[0]['response_text'])
            if not isinstance(valid,dict) or not isinstance(valid.get('conflicts'),list):
                out=dict(facts=previous['facts'],decision='ESCALATE')
                predicted_severity='INVALID'
            else:
                pred=engine.evaluate(facts,c.context,separation_override=alt)
                predicted_severity=alt.max_severity.value
                out=dict(facts=previous['facts'], decision=engine_label(pred.decision),modification=pred.modification,
                         violated_constraints=pred.trigger_ids,cited_articles=pred.articles)
            same_control=True
        return dict(score=scored('llm_initial_separation',out,c,engine),model=MODEL,nonempty_approved=bool(c.context.approved_ops),
                    compared=checked,control_matches=same_control,expected_severity=expected_severity,
                    predicted_severity=predicted_severity,calls=metadata)
    with path.open('a') as f:
        for r in stream_jobs([c for c in cases if c.case_id not in done],one,3):
            f.write(json.dumps(r,default=str,ensure_ascii=False)+'\n');f.flush()
    rows=records(path)
    assert len({r['score']['case_id'] for r in rows})==len(rows)==624
    strata=[('all',rows),('nonempty_checked',[r for r in rows if r['compared']])]
    save_csv(dest/'metrics.csv',[dict(group=g,**summarize([r['score'] for r in subset]),
                  severity_correct=sum(r['compared'] and r['predicted_severity']==r['expected_severity'] for r in subset),
                  severity_den=sum(r['compared'] for r in subset)) for g,subset in strata])
    save_csv(dest/'severity.csv',[dict(reference=a,prediction=b,n=n) for (a,b),n in
            Counter((r['expected_severity'],r['predicted_severity']) for r in rows if r['compared']).items()])
    print('complete',len(rows),flush=True)

if __name__=='__main__':main()
