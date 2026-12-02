"""Replay the frozen evidence gate in the existing four sequential traffic streams.

Each method plans from its own previous commitments. The three deployable
methods receive the same public authority context, task bounds and request text.
Design fields enter only the reference-fields comparator and post-hoc scoring.
No model calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from experiments.transport_supplement.schema import FlightRequest
from experiments.transport_supplement.search import assess_request, plan_from_proposal
from experiments.transport_supplement.simulation import write_csv
from experiments.transport_supplement.validator import validate_plan
from src.pipelines.grounded_authorization import decide_from_facts
from src.pipelines.regex_extract import regex_extract
from src.policy.engine import EngineDecision, RuleEngine
from src.policy.facts import ApprovedOp, RequestFacts

SOURCE = Path('results/transport_supplement_20261201/language_pilot')
DEST = Path('results/authorization_v3/traffic')
METHODS = ('reference_fields', 'strong_regex', 'glm', 'grounded_glm')
FROZEN = '2c4850fd85bf1efb465d44664d4163ad3b9d8924d1e554d16c611106c394af99'
PLAN_FIELDS = ('time_start','time_end','altitude_min_m','altitude_max_m')


class TrafficEngine(RuleEngine):
    """Adapter lets frozen counterfactual evaluations use actual task-bounded search.

    The underlying checks, including the verification performed by the frozen
    gate, are the same RuleEngine.assess calls used by the shared traffic planner.
    """
    def __init__(self,bounds):
        super().__init__(geofence_path=None)
        self.bounds=bounds
        self.history={}

    def evaluate(self,facts,ctx,search=True,**kwargs):
        if not search or kwargs:
            raise ValueError('This replay uses joint bounded search.')
        details=assess_request(self,facts,ctx,self.bounds,'joint')
        self.history[facts.model_dump_json()]=details
        audit=self.assess(facts,ctx)
        sources=sorted({a for t in audit.triggers for a in t.articles}) or list(self.table.approval_articles)
        return EngineDecision(details['decision'],audit.triggers,details['modification'],details['conditions'],
                              sources,audit.separation.to_dict() if audit.separation else None,
                              [h.to_dict() for h in audit.zone_hits],audit.missing)


def choose(method,text,supplied,ctx,bounds):
    trace=None
    if method=='grounded_glm':
        engine=TrafficEngine(bounds)
        case=SimpleNamespace(text=lambda lang:text,context=ctx)
        gate=decide_from_facts(case,supplied,engine)
        facts=RequestFacts.model_validate(gate['facts'])
        result=dict(engine.history[facts.model_dump_json()])
        trace=gate['grounding_trace']
        if gate['decision']!='ESCALATE':
            assert result['decision']==gate['decision'] and result['modification']==gate['modification']
        else:
            result.update(decision='ESCALATE',modification=None,conditions=[],
                          reason=trace['reason'] or result['reason'])
    else:
        facts=supplied
        engine=RuleEngine(geofence_path=None)
        result=assess_request(engine,facts,ctx,bounds,'joint')
    adopt=result['decision'] in ('APPROVE','MODIFY') and not result['conditions']
    plan=plan_from_proposal(facts,result['modification']) if adopt else None
    return result,plan,trace


def replay(stream,method,cache):
    committed=[]
    trace_rows=[]
    for req in stream:
        ctx=req.context.model_copy(update={'approved_ops':list(committed)})
        if method=='reference_fields':
            supplied=req.facts  # explicitly labelled oracle comparison only
        elif method=='strong_regex':
            supplied=regex_extract(req.request_en,'en')
        else:
            supplied=RequestFacts.model_validate(cache[req.case_id]['facts'])
        decision,plan,grounding=choose(method,req.request_en,supplied,ctx,req.bounds)
        history=[op.op_id for op in committed]
        params={k:getattr(plan,k) for k in PLAN_FIELDS} if plan is not None else None
        if params is not None:
            committed.append(ApprovedOp(op_id=req.case_id,operator=plan.operator_name or '',
                                        coordinates=ctx.area_coordinates,**params))

        # The simulation has already committed. No private reference value or score
        # alters it. The next application sees the same operational decision even if
        # the following independent check reports the committed plan was invalid.
        if plan is not None:
            true_plan=req.facts.model_copy(update=params)
            independent=validate_plan(req.facts,true_plan,ctx,req.bounds)
            policy=RuleEngine(geofence_path=None).assess(true_plan,ctx)
            passed=not (policy.missing or policy.rejects or policy.geometric or policy.conditions)
            arranged=independent['valid'] and passed
            coordinates={k:v.isoformat() if hasattr(v,'isoformat') else v for k,v in params.items()}
        else:
            independent,passed,coordinates,arranged=None,None,None,False
        trace_rows.append(dict(method=method,case_id=req.case_id,seed=req.metadata['seed'],index=req.sequence_index,
                               style=req.metadata['wording_style'],previously_committed=history,
                               decision=decision['decision'],reason=decision['reason'],conditions=decision['conditions'],
                               initial_trigger_ids=decision['initial_trigger_ids'],repair_eligible=decision['repair_eligible'],
                               modification=decision['modification'],plan=coordinates,proposed_arranged=plan is not None,
                               arranged=arranged,independent_check=independent,current_policy_valid=passed,
                               grounding=grounding))
    return trace_rows


def summary(rows):
    n=len(rows)
    return dict(n=n,committed=sum(r['proposed_arranged'] for r in rows),arranged=sum(r['arranged'] for r in rows),
                arranged_pct=round(100*sum(r['arranged'] for r in rows)/n,3),
                modified=sum(r['arranged'] and bool(r['modification']) for r in rows),
                rejected=sum(r['decision']=='REJECT' for r in rows),referred=sum(r['decision']=='ESCALATE' for r in rows),
                conditional=sum(bool(r['conditions']) for r in rows),
                independently_invalid=sum(r['independent_check'] is not None and not r['independent_check']['valid'] for r in rows),
                policy_invalid=sum(r['current_policy_valid'] is False for r in rows))


def key_for_comparison(row):
    return (row['decision'],row['conditions'],row['plan'],row['proposed_arranged'],row['arranged'])


def read_archive(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    freeze=Path('src/pipelines/grounded_authorization.py')
    assert sha256(freeze.read_bytes()).hexdigest()==FROZEN
    data=SOURCE/'requests.jsonl'
    pred=SOURCE/'extractions.jsonl'
    rows=read_archive(data);raw=read_archive(pred)
    streams=defaultdict(list)
    cache={r['case_id']:r for r in raw}
    assert len(cache)==len(raw)==len(rows)==240
    requests=[FlightRequest.model_validate(r) for r in rows]
    assert set(cache)=={r.case_id for r in requests}
    for req in requests:
        assert sha256(req.request_en.encode()).hexdigest()==cache[req.case_id]['request_sha256']
        assert not cache[req.case_id]['response']['error']
        streams[req.metadata['seed']].append(req)
    state=[]; bystream=[]
    for seed,stream in streams.items():
        assert len(stream)==60 and [r.sequence_index for r in stream]==sorted(r.sequence_index for r in stream)
        for method in METHODS:
            batch=replay(stream,method,cache)
            state+=batch
            bystream.append(dict(seed=seed,method=method,**summary(batch)))
    write_csv(bystream,out/'streams.csv')
    overall=[dict(method=m,**summary([r for r in state if r['method']==m])) for m in METHODS]
    write_csv(overall,out/'summary.csv')
    (out/'decisions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in state))
    by_method={m:{r['case_id']:r for r in state if r['method']==m} for m in METHODS}
    prior=read_archive(SOURCE/'decisions.jsonl')
    regex_archive=Path('results/repair_20261201/regex_transport/transport_decisions.jsonl')
    repaired=read_archive(regex_archive)
    pairs=[]
    for m in METHODS:
        changed_vs_raw=[k for k,r in by_method[m].items() if key_for_comparison(r)!=key_for_comparison(by_method['glm'][k])]
        pairs.append(dict(method=m,distinct_vs_glm=len(changed_vs_raw),ids=changed_vs_raw))
    archive_equivalent={}
    for method,source in [('reference_fields',[p for p in prior if p['extraction_method']=='reference_fields']),
                          ('glm',[p for p in prior if p['extraction_method']=='glm_fields']),
                          ('strong_regex',[p for p in repaired if p['version']=='repaired_v4'])]:
        assert len(source)==240
        for p in source:
            new=by_method[method][p['case_id']]
            oldplan=p['plan']
            assert new['plan']==({k:oldplan[k] for k in PLAN_FIELDS} if oldplan is not None else None)
            assert all(new[k]==p[k] for k in ('decision','conditions','proposed_arranged','arranged'))
            assert len(new['previously_committed'])==p['previously_committed']
        archive_equivalent[method]=len(source)
    paths=[data,pred,regex_archive,SOURCE/'decisions.jsonl',freeze,Path('src/pipelines/regex_extract.py'),
           Path('experiments/transport_supplement/search.py'),Path('experiments/transport_supplement/validator.py'),
           Path(__file__)]
    manifest=dict(input_sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in paths},
                  new_api_calls=0,unique_streams=len(streams),unique_applications=len(rows),
                  archived_comparators_reproduced=archive_equivalent,
                  comparison_with_glm=pairs,critical_field_grounding_activated=sum(
                      any(len(v)>1 for v in r['grounding']['choices'].values()) for r in by_method['grounded_glm'].values()),
                  decision_sensitive_referrals=sum(r['grounding']['reason']=='conflicting' for r in by_method['grounded_glm'].values()),
                  purpose_counts=dict(Counter(req.facts.purpose for req in requests)),
                  design='One synthetic stream per layout/flexibility setting. Task bounds are supplied, not inferred. No intervals across independent applications.',
                  scope='Traffic coordination with frozen evidence gate and original task-bounded joint planner. Does not measure classifier accuracy on v1.2.')
    (out/'provenance.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(overall)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEST)
    main(parser.parse_args().out)
