"""Apply the registered, frozen authorization pipeline to each evolving traffic history."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.authorization_v3.ablate import Application
from experiments.authorization_v3.extract import MODEL
from experiments.authorization_v3.traffic_replay import (
    SOURCE, METHODS, PLAN_FIELDS, TrafficEngine, key_for_comparison,
)
from experiments.authorization_v3.traffic_replay import read_archive, replay, summary
from experiments.common import load_env
from experiments.transport_supplement.schema import FlightRequest
from experiments.transport_supplement.search import plan_from_proposal
from experiments.transport_supplement.simulation import write_csv
from experiments.transport_supplement.validator import validate_plan
from src.llm.providers import LLMClient, LLMResponse
from src.pipelines.base import RunContext
from src.pipelines.parsing import parse_facts, extract_json
from src.pipelines.policy_sensitive_authorization import PolicySensitiveAuthorization
from src.pipelines.prompts import extract_messages
from src.policy.engine import RuleEngine
from src.policy.facts import ApprovedOp, RequestFacts

OUT = Path('results/full_evaluation/transport_support/language')
FINAL = 'policy_sensitive_authorization'
BUDGET = 1_000_000


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str)+'\n')


def save_rows(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False, default=str)+'\n' for r in rows))


def real_call(client, messages, cap):
    reply = client.chat(MODEL, messages, temperature=0.0, json_mode=True, thinking=False,
                        sample_idx=0, max_tokens=cap, max_retries=2)
    if reply.error or not reply.text.strip():
        raise RuntimeError(f'GLM response unavailable: {reply.error}')
    return reply


def extract_current(req, client, historical):
    dest = OUT/'first_responses'/f'{req.case_id}.json'
    app = Application('en',req.request_en,req.context)
    messages = extract_messages(app,'en')
    key = digest(messages)
    if dest.exists():
        row = json.loads(dest.read_text())
        assert row['messages_sha256'] == key
        return row
    reply = real_call(client,messages,2048)
    fields,warnings=parse_facts(extract_json(reply.text))
    row = dict(case_id=req.case_id, request_sha256=hashlib.sha256(req.request_en.encode()).hexdigest(),
               messages_sha256=key,old_messages_sha256=historical['messages_sha256'],
               response=reply.to_dict(), facts=fields.model_dump(mode='json'), warnings=warnings)
    assert row['request_sha256']==historical['request_sha256']
    save_json(dest,row)
    return row


class ArchivedFirstStage:
    def __init__(self,client,row):
        self.client=client
        self.row=row
        self.read=None
        self.called=0

    def chat(self,model,messages,**params):
        assert model==MODEL and params['temperature']==0 and not params['thinking'] and params['json_mode']
        self.called+=1
        if self.called==1:
            assert params['max_tokens']==2048 and digest(messages)==self.row['messages_sha256']
            return LLMResponse(**self.row['response'])
        assert self.called==2 and params['max_tokens']==1024
        dest=OUT/'evidence_responses'/f'{self.row["case_id"]}.json'
        if dest.exists():
            self.read=json.loads(dest.read_text())
            assert self.read['messages_sha256']==digest(messages)
            return LLMResponse(**self.read['response'])
        reply=real_call(self.client,messages,params['max_tokens'])
        self.read=dict(case_id=self.row['case_id'],messages_sha256=digest(messages),
                       messages=messages,response=reply.to_dict())
        save_json(dest,self.read)
        return reply


def replay_final(stream, rows, client):
    history=[]
    audits=[]
    for req in stream:
        ctx=req.context.model_copy(update={'approved_ops':list(history)})
        engine=TrafficEngine(req.bounds)
        source=ArchivedFirstStage(client,rows[req.case_id])
        app=Application('en',req.request_en,ctx)
        answer=PolicySensitiveAuthorization(RunContext(client=source,model=MODEL,engine=engine)).decide(app,0)
        firstfacts=RequestFacts.model_validate(answer['facts'])
        decision=answer['decision']
        details=engine.history.get(firstfacts.model_dump_json())
        if details is None and decision!='ESCALATE':
            raise ValueError(f'No decision provenance for {req.case_id}')
        details=details or {}
        conditions=answer['conditions']
        proposal=answer['modification']
        if decision in ('APPROVE','MODIFY') and not conditions:
            plan=plan_from_proposal(firstfacts,proposal)
            params={k:getattr(plan,k) for k in PLAN_FIELDS}
            op=ApprovedOp(op_id=req.case_id,operator=plan.operator_name or '',
                          coordinates=ctx.area_coordinates,**params)
            ids=[o.op_id for o in history]
            history.append(op)
            true_plan=req.facts.model_copy(update=params)
            external=validate_plan(req.facts,true_plan,ctx,req.bounds)
            checked=RuleEngine(geofence_path=None).assess(true_plan,ctx)
            passed=not (checked.missing or checked.rejects or checked.geometric or checked.conditions)
            valid=external['valid'] and passed
            plan_json={k:v.isoformat() if hasattr(v,'isoformat') else v for k,v in params.items()}
        else:
            ids=[o.op_id for o in history]
            external,passed,valid,plan_json=None,None,False,None
        trace=dict(method=FINAL,case_id=req.case_id,seed=req.metadata['seed'],index=req.sequence_index,
                   style=req.metadata['wording_style'],previously_committed=ids,
                   decision=decision,reason=answer['source_review'].get('reason') or details.get('reason'),
                   conditions=conditions,initial_trigger_ids=details.get('initial_trigger_ids'),
                   repair_eligible=details.get('repair_eligible'),modification=proposal,
                   plan=plan_json,proposed_arranged=plan_json is not None, arranged=bool(valid),
                   independent_check=external,current_policy_valid=passed,
                   source_review=answer['source_review'],first_response_file=f'first_responses/{req.case_id}.json',
                   evidence_response_file=f'evidence_responses/{req.case_id}.json' if source.read else None,
                   final_report=answer)
        audits.append(trace)
    return audits


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for sub in ('first_responses','evidence_responses'):
        (OUT/sub).mkdir(exist_ok=True)
    load_env()
    requests=[FlightRequest.model_validate(r) for r in read_archive(SOURCE/'requests.jsonl')]
    history={r['case_id']:r for r in read_archive(SOURCE/'extractions.jsonl')}
    assert len(requests)==len(history)==len({r.case_id for r in requests})==240
    client=LLMClient()
    with ThreadPoolExecutor(max_workers=4) as pool:
        found=pool.map(lambda r:extract_current(r,client,history[r.case_id]),requests)
        current={r['case_id']:r for r in found}
    print('Completed 240 current extraction responses',flush=True)
    streams=defaultdict(list)
    for req in requests:
        streams[req.metadata['seed']].append(req)
    for stream in streams.values():
        assert len(stream)==60 and [r.sequence_index for r in stream]==list(range(60))
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches=list(pool.map(lambda s:replay_final(s,current,client),streams.values()))
    audits=[r for batch in batches for r in batch]
    for method in METHODS:
        for stream in streams.values():
            audits.extend(replay(stream,method,history))
    # Isolate the effect of current extraction wording from source-based rereading.
    for stream in streams.values():
        for r in replay(stream,'glm',current):
            r['method']='current_glm_fields_joint'
            audits.append(r)
    save_rows(OUT/'decisions.jsonl',audits)
    methods=[FINAL,'current_glm_fields_joint',*METHODS]
    stats=[dict(method=m,**summary([r for r in audits if r['method']==m])) for m in methods]
    write_csv(stats,OUT/'summary.csv')
    write_csv([dict(method=m,seed=s,**summary([r for r in audits if r['method']==m and r['seed']==s]))
               for m in methods for s in streams],OUT/'streams.csv')
    by_method={m:{r['case_id']:r for r in audits if r['method']==m} for m in methods}
    comparison={m:sum(key_for_comparison(r)!=key_for_comparison(by_method[FINAL][k])
                      for k,r in method.items()) for m,method in by_method.items()}
    calls=[json.loads(f.read_text())['response'] for f in (OUT/'first_responses').glob('*.json')]
    readings=[json.loads(f.read_text())['response'] for f in (OUT/'evidence_responses').glob('*.json')]
    tokens=sum(r['prompt_tokens']+r['completion_tokens'] for r in calls+readings if not r['cached'])
    assert tokens <= BUDGET
    paths=['src/pipelines/policy_sensitive_authorization.py','src/pipelines/prompts.py',
           'src/pipelines/grounded_authorization.py','src/pipelines/evidence_authorization.py',
           'src/pipelines/conditional_authorization.py','src/policy/engine.py','data/constraints/constraints.yaml',
           'experiments/transport_supplement/search.py','experiments/transport_supplement/validator.py',
           str(SOURCE/'extractions.jsonl'),str(SOURCE/'requests.jsonl'),__file__]
    save_json(OUT/'manifest.json',dict(unique_requests=240,streams=4,extractions=len(calls),second_reads=len(readings),
        new_non_cached_provider_calls=sum(not r['cached'] for r in calls+readings),
        new_non_cached_provider_tokens=tokens,planning_comparison_differences=comparison,
        changed_extraction_message_digests=sum(x['messages_sha256']!=x['old_messages_sha256'] for x in current.values()),
        inputs_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        evaluation='Each method sees its own commitments and same task bounds. No labels before commit. '
        'Archived first-stage/current frozen messages verified by hash. Four synthetic English streams.'))
    print(stats,flush=True)
if __name__=='__main__':
    main()
