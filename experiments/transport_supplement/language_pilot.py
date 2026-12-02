"""Live extraction + bounded scheduling pilot, not the full reviewed CG-LLM.

Uses the original extraction prompt unchanged. Task bounds are structured
inputs shared by every scheduler. Machine-authored synthetic wording is not
independently annotated human data. No truth-based admission filtering.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from statistics import mean
import time

from experiments.common import load_env
from src.benchmark.schema import Case, Gold
from src.llm.providers import LLMClient
from src.pipelines.parsing import extract_json, parse_facts
from src.pipelines.prompts import extract_messages
from src.pipelines.regex_extract import regex_extract
from src.policy.facts import RequestFacts
from .simulation import generate_stream, run_batch, write_csv

OUT = Path('results/transport_supplement_20261201/language_pilot')
CRITICAL = ['operator_type', 'commercial', 'purpose', 'mtow_kg',
            'real_name_registered', 'operation_certificate', 'pilot_license',
            'liability_insurance', 'survey_qualification', 'altitude_min_m',
            'altitude_max_m', 'time_start', 'time_end', 'bvlos', 'lighting']
PURPOSE = {'aerial_photography':'aerial photography and filming',
           'surveying':'topographic surveying and mapping',
           'infrastructure_inspection':'inspection of the facility we operate',
           'environmental_monitoring':'coastal water-quality monitoring'}


def application(req, style):
    f=req.facts
    p=PURPOSE[f.purpose]; start=f.time_start; end=f.time_end
    lo=f.altitude_min_m; hi=f.altitude_max_m
    credentials=('The aircraft has valid real-name registration. '
                 'Our company holds a valid Civil UA Operation Certificate. '
                 'The remote pilot holds a valid pilot licence. '
                 'Liability insurance is in force. '
                 'Our surveying and mapping qualification is valid. '
                 'The aircraft has valid airworthiness documentation. '
                 'An agricultural operating certificate is also held. ')
    equipment=('This routine flight will remain within visual line of sight. '
               'Navigation lights and detect-and-avoid equipment are fitted. '
               'The request does not involve a prohibited activity.')
    if style=='canonical':
        return (f'Our company {f.operator_name} plans to conduct commercial {p}. '
                f'The aircraft is a Synthetic Inspection UAS, with maximum take-off weight 9.2 kg. '
                f'We request the submitted area on {start:%Y-%m-%d} from {start:%H:%M} to {end:%H:%M}, '
                f'at {lo:g}-{hi:g} m above ground. '+credentials+equipment)
    if style=='narrative':
        return (f'Please process a commercial {p} request for {f.operator_name}, a company. '
                f'On {start:%d %B %Y}, the work begins at {start:%H:%M} and finishes at {end:%H:%M}. '
                f'The requested lower height is {lo:g} metres above ground; the upper height is {hi:g} metres. '
                'The operating area is supplied separately. We will use a Synthetic Inspection UAS '
                'whose maximum take-off weight is 9.2 kilograms. '+equipment+' '+credentials)
    return (f'Applicant: {f.operator_name} (company). Purpose: commercial {p}. '
            f'Aircraft: Synthetic Inspection UAS; maximum take-off weight: 9200 grams. '
            f'Operating date: {start:%Y-%m-%d}. Requested start: {start:%H:%M}; requested end: {end:%H:%M}. '
            f'Flight band above ground: {lo:g} to {hi:g} metres. The polygon accompanies this request. '
            +credentials+equipment)


def as_case(req):
    # The legacy prompt API needs a Case object; gold never enters extract_messages.
    return Case(case_id=req.case_id, recipe='transport_synthetic_pilot',
                context=req.context, texts={'en':req.request_en},
                gold=Gold(decision='UNLABELLED', intent='UNLABELLED', facts={}))


def equivalent(a,b):
    if hasattr(a,'isoformat'):a=a.isoformat()
    if hasattr(b,'isoformat'):b=b.isoformat()
    if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)):
        return abs(a-b)<1e-6
    return a==b


def extract_one(client, req, model):
    messages=extract_messages(as_case(req),'en')
    t=time.perf_counter()
    r=client.chat(model,messages,temperature=0.,json_mode=True,thinking=False,max_retries=1)
    facts,warnings=parse_facts(extract_json(r.text))
    return {'case_id':req.case_id,'style':req.metadata['wording_style'],
            'request_sha256':hashlib.sha256(req.request_en.encode()).hexdigest(),
            'messages_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),
            'facts':facts.model_dump(mode='json'),'warnings':warnings,
            'response':r.to_dict(),'elapsed_s':time.perf_counter()-t}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--model',default='glm-5.3-flash');parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--requests',type=int,default=60);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    styles=['canonical','narrative','dispatch_memo'];streams=[]
    for seed,layout,flex in [(900,'uniform','tight'),(901,'uniform','flexible'),(902,'hotspot','tight'),(903,'hotspot','flexible')]:
        stream=generate_stream(seed,args.requests,layout,flex)
        for i,req in enumerate(stream):
            req.metadata['wording_style']=styles[i%3]
            req.request_en=application(req,styles[i%3])
        streams.append(stream)
    requests=[r for stream in streams for r in stream]
    input_file=args.out/'requests.jsonl'
    blob=''.join(r.model_dump_json()+'\n' for r in requests)
    if input_file.exists() and input_file.read_text()!=blob:
        raise SystemExit('Inputs changed; use a fresh output directory.')
    input_file.write_text(blob)
    config={'design':'four paired method-comparison streams; one seed per layout/flexibility stratum',
            'model':args.model,'n_requests':len(requests),'seeds':[900,901,902,903],
            'wording':'three prespecified machine-authored styles, balanced in each stream',
            'claim':'LLM extraction + deterministic bounded joint scheduling; no explanation/review stage',
            'gold':'synthetic design fields; no expert ground truth or real applications',
            'task_bounds':'supplied in structured form equally to all schedulers, not extracted by the LLM',
            'admission':'predicted-fact decisions commit without oracle filtering; validation scores outcomes',
            'timing':'uncached extraction latency separately from scheduler; no complete-authorization-service timing',
            'temperature':0,'thinking':False,'workers':args.workers,
            'critical_fields':CRITICAL,'uncertainty':'descriptive pilot; no inferential intervals from four heterogeneous streams',
            'input_sha256':hashlib.sha256(blob.encode()).hexdigest()}
    cfg=args.out/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise SystemExit('Configuration differs; use a fresh output directory.')
    cfg.write_text(json.dumps(config,indent=2))
    if args.prepare_only:return
    load_env();client=LLMClient();client.spec(args.model).timeout_s=45
    responses=args.out/'extractions.jsonl';existing={}
    if responses.exists():
        for line in responses.read_text().splitlines():
            r=json.loads(line)
            # Failed calls remain recorded and are not silently re-selected away.
            existing[r['case_id']]=r
    pending=[r for r in requests if r.case_id not in existing]
    with responses.open('a') as output,ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(extract_one,client,r,args.model):r.case_id for r in pending}
        for i,future in enumerate(as_completed(futures),1):
            row=future.result();existing[row['case_id']]=row
            output.write(json.dumps(row,ensure_ascii=False)+'\n');output.flush()
            if i%10==0 or i==len(pending):print(f'extracted {len(existing)}/{len(requests)}',flush=True)
    field_rows=[];summaries=[];result_rows=[]
    for stream in streams:
        methods={'reference_fields':None,
                 'regex_fields':{r.case_id:regex_extract(r.request_en,'en') for r in stream},
                 'glm_fields':{r.case_id:RequestFacts.model_validate(existing[r.case_id]['facts']) for r in stream}}
        for method,facts in methods.items():
            records,summary=run_batch(stream,'joint',facts_by_id=facts)
            summary['extraction_method']=method;summaries.append(summary)
            for r in records:r['extraction_method']=method
            result_rows.extend(records)
            if facts is not None:
                for req in stream:
                    for f in CRITICAL:
                        a=getattr(facts[req.case_id],f);b=getattr(req.facts,f)
                        field_rows.append({'case_id':req.case_id,'method':method,'style':req.metadata['wording_style'],
                                           'field':f,'correct':equivalent(a,b),'predicted':str(a),'reference':str(b)})
    (args.out/'decisions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result_rows))
    write_csv(summaries,args.out/'batch_results.csv');write_csv(field_rows,args.out/'field_results.csv')
    by_method=[]
    for method in ['reference_fields','regex_fields','glm_fields']:
        rs=[r for r in result_rows if r['extraction_method']==method]
        fs=[r for r in field_rows if r['method']==method]
        correct_ids=[all(x['correct'] for x in fs if x['case_id']==req.case_id) for req in requests] if fs else []
        by_method.append({'method':method,'n_requests':len(rs),
                          'arranged_n':sum(r['arranged'] for r in rs),
                          'arranged_pct':100*mean(r['arranged'] for r in rs),
                          'proposed_n':sum(r['proposed_arranged'] for r in rs),
                          'independent_invalid_n':sum(r['independent_check'] is not None and not r['independent_check']['valid'] for r in rs),
                          'policy_invalid_n':sum(r['current_policy_valid'] is False for r in rs),
                          'escalated_n':sum(r['decision']=='ESCALATE' for r in rs),
                          'conditional_n':sum(bool(r['conditions']) for r in rs),
                          'critical_field_accuracy_pct':100*mean(x['correct'] for x in fs) if fs else None,
                          'all_critical_fields_correct_pct':100*mean(correct_ids) if correct_ids else None})
    write_csv(by_method,args.out/'summary.csv')
    field_summary=[]
    for method in ['regex_fields','glm_fields']:
        for style in styles:
            for field in CRITICAL:
                fs=[r for r in field_rows if r['method']==method and r['style']==style and r['field']==field]
                field_summary.append({'method':method,'style':style,'field':field,'n':len(fs),
                                      'correct_n':sum(r['correct'] for r in fs),
                                      'accuracy_pct':100*mean(r['correct'] for r in fs)})
    write_csv(field_summary,args.out/'field_summary.csv')
    raw=list(existing.values());uncached=[r['response'] for r in raw if not r['response']['cached'] and not r['response']['error']]
    usage={'requests':len(raw),'errors':sum(bool(r['response']['error']) for r in raw),
           'cache_hits':sum(r['response']['cached'] for r in raw),
           'prompt_tokens':sum(r['response']['prompt_tokens'] for r in raw),
           'completion_tokens':sum(r['response']['completion_tokens'] for r in raw),
           'billed_cost_cny_estimate':sum(r['cost_cny'] for r in uncached),
           'cost_note':'Estimate from existing model-registry prices; zero configured price is not an invoice.',
           'configured_price_in_per_million':client.spec(args.model).price_in,
           'configured_price_out_per_million':client.spec(args.model).price_out,
           'uncached_extraction_latency_s_mean':mean(r['latency_s'] for r in uncached) if uncached else None}
    (args.out/'usage.json').write_text(json.dumps(usage,indent=2))
    print(json.dumps({'summary':by_method,'usage':usage},indent=2),flush=True)

if __name__=='__main__':main()
