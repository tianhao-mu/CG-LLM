"""Complete the frozen FairBaseline using an exact-prompt, single-owner work ledger."""
import argparse
from dataclasses import replace
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import sqlite3
from pathlib import Path
from experiments.authorization_v3.ablate import Application
from experiments.authorization_v3.baseline_input_audit import LocalCapture, render
from experiments.authorization_v3.evaluate import fingerprint, scored, summarize, save_csv
from experiments.repair_20261201.fair_baselines import FairBaseline
from experiments.common import ROOT,load_env
from src.benchmark.schema import load_cases
from src.llm.cache import cache_key
from src.llm.providers import LLMClient
from src.pipelines.base import RunContext
from src.pipelines.baselines import parse_decision_output
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever

MODEL='glm-5.3-flash'
DATA=ROOT/'data/benchmark/v1_2_1'
OUT=ROOT/'results/full_evaluation/prompt_baseline'
CAP=2048

def suite():
    paths=['cases.jsonl','paraphrased.jsonl','perturbed.jsonl']
    cases=[c for path in paths for c in load_cases(DATA/path) if c.split=='test']
    clean={c.case_id:c for c in cases if not c.parent_id}
    for c in cases:
        for lang in ('en','zh'):
            yield c,lang,(c.perturbation or 'clean')+'_'+lang,not c.parent_id or c.text(lang)!=clean[c.parent_id].text(lang)

def connect():
    OUT.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(OUT/'jobs.sqlite',timeout=45)
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS jobs(key TEXT PRIMARY KEY, lang TEXT NOT NULL, body TEXT NOT NULL,
       response TEXT, prompt INTEGER, completion INTEGER, charged INTEGER, retries INTEGER, finish TEXT);
    CREATE TABLE IF NOT EXISTS members(group_name TEXT, lang TEXT, case_id TEXT, key TEXT, changed INTEGER,
       PRIMARY KEY(group_name,case_id));
    ''')
    return db

def design(client,db):
    capture=LocalCapture()
    spec=client.spec(MODEL)
    engine=RuleEngine()
    contexts={l:RunContext(client=capture,model=MODEL,engine=engine,lang=l,retriever=HybridRetriever(lang=l,mode='bm25')) for l in ('en','zh')}
    for case,lang,group,changed in suite():
        _,msgs,opt=render(FairBaseline,contexts[lang],Application(lang,case.text(lang),case.context),capture)
        parts=dict(provider=spec.provider,model=spec.model,messages=msgs,temperature=opt['temperature'],
                   max_tokens=CAP,json_mode=True,thinking=opt['thinking'],sample_idx=opt['sample_idx'])
        prefix=dict(cache_version=2,base_url=spec.base_url.rstrip('/'),extra_body=spec.thinking_param,seed=None)
        key=cache_key(**parts,**prefix)
        if not db.execute('SELECT 1 FROM jobs WHERE key=?',(key,)).fetchone():
            payload=next((r for k in [key,cache_key(**dict(parts,temperature=0),**prefix),cache_key(**parts)]
                          if (r:=client.cache.get(k)) and not r.get('error')),None)
            row=(payload['text'],payload['prompt_tokens'],payload['completion_tokens'],0,0,payload['meta'].get('finish_reason')) if payload else (None,None,None,None,None,None)
            db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)',(key,lang,json.dumps(msgs,ensure_ascii=False),*row))
        db.execute('INSERT OR REPLACE INTO members VALUES(?,?,?,?,?)',(group,lang,case.case_id,key,changed))
    db.commit()
    forecast=[]
    for lang in ('en','zh'):
        done,n,mean=db.execute('SELECT COUNT(response),COUNT(*),AVG(prompt+completion) FROM jobs WHERE lang=?',(lang,)).fetchone()
        forecast.append(dict(lang=lang,distinct=n,found=done,missing=n-done,mean_tokens_per_cache_hit=mean,estimated_missing_tokens=round((n-done)*(mean or 4300))))
    grouped=[dict(group=g,all_cases=n,changed=ch) for g,n,ch in db.execute('SELECT group_name,COUNT(*),SUM(changed) FROM members GROUP BY group_name')]
    raw={'benchmark':'v1.2.1','model':MODEL,'cap':CAP,'temperature':0.0,'stage':'first complete design',
         'forecast':forecast,'groups':grouped}
    initial=OUT/'design.json'
    target=OUT/'cache_inventory_latest.json' if initial.exists() else initial
    if target!=initial:raw['stage']='cache inventory at a subsequent run'
    target.write_text(json.dumps(raw,ensure_ascii=False,indent=2))
    print('Forecast:',forecast,flush=True)

def trace(db):
    files=[DATA/p for p in ('cases.jsonl','paraphrased.jsonl','perturbed.jsonl')]
    files += [ROOT/p for p in ('experiments/full_evaluation/prompt_baseline.py','experiments/repair_20261201/fair_baselines.py','experiments/authorization_v3/baseline_input_audit.py',
        'experiments/authorization_v3/evaluate.py','experiments/glm_framework_pilot_20261201/modifications.py',
        'src/policy/engine.py','src/policy/modification.py','src/pipelines/baselines.py','src/pipelines/base.py',
        'src/rag/hybrid.py','src/llm/providers.py','experiments/configs/models.yaml')]
    manifest={'model':MODEL,'temperature':0.0,'sample_index':0,'json_mode':True,'reasoning_effort':'low',
        'completion_cap':CAP,'retriever':'HybridRetriever, BM25, in the application language',
        'benchmark':'v1_2_1 test','decision_scoring':'Reference outcomes include ESCALATE. UPR denominator: reference MODIFY and REJECT.',
        'changes':'Literal application-text comparison with same-language parent. Unchanged variants reuse the exact stored input hash.',
        'inputs':'Full input messages are stored in jobs.sqlite. Applications passed to the prompt contain only text and runtime context.',
        'hashes':{str(f.relative_to(ROOT)):fingerprint(f) for f in files}}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))

def run(client,db,workers,budget):
    # During an explicitly recorded graceful transport handoff the previous
    # executor joins every in-flight call. Those few raw responses can reach
    # the shared cache before the exiting collector writes its own row.
    handoff=OUT/'handoff.json'
    if handoff.exists():
        snapshot=json.loads(handoff.read_text())
        recovered=[]
        for k in snapshot['unreturned_at_signal']:
            if not db.execute('SELECT 1 FROM jobs WHERE key=? AND response IS NULL',(k,)).fetchone():continue
            payload=client.cache.get(k)
            if not payload or payload.get('error'):continue
            db.execute('UPDATE jobs SET response=?,prompt=?,completion=?,charged=1,retries=?,finish=? WHERE key=?',
                (payload['text'],payload['prompt_tokens'],payload['completion_tokens'],payload.get('retries',0),
                 payload['meta'].get('finish_reason'),k))
            recovered.append(k)
        db.commit()
        if recovered:
            (OUT/'handoff_recovered.json').write_text(json.dumps(recovered,indent=2))
            print('Recovered completed in-flight responses:',len(recovered),flush=True)
    db.execute('CREATE INDEX IF NOT EXISTS member_by_key ON members(key,group_name)');db.commit()
    pending=db.execute("""SELECT j.key,j.body FROM jobs j WHERE j.response IS NULL
                       ORDER BY CASE WHEN EXISTS (SELECT 1 FROM members m WHERE m.key=j.key
                       AND m.group_name IN ('clean_en','clean_zh')) THEN 0
                       WHEN j.lang='en' THEN 1 ELSE 2 END,j.rowid""").fetchall()
    used=db.execute('SELECT coalesce(SUM(CASE WHEN charged THEN prompt+completion ELSE 0 END),0) FROM jobs').fetchone()[0]
    count=0
    def one(pair):
        key,body=pair
        r=client.chat(MODEL,json.loads(body),temperature=0.0,max_tokens=CAP,json_mode=True,max_retries=3)
        if r.error:raise RuntimeError(r.error)
        return (r.text,r.prompt_tokens,r.completion_tokens,int(not r.cached),r.retries,r.meta.get('finish_reason'),key)
    # This lane can receive vacated transport slots from other jobs. Model and
    # inference settings remain frozen. A changed limit affects only new sends.
    plan=OUT/'transport_workers'
    max_workers=max(workers,12)
    client.registry[MODEL]=replace(client.spec(MODEL),concurrency=max_workers)
    with ThreadPoolExecutor(max_workers) as pool:
        outstanding=set()
        pos=0
        fail=None
        while pos<len(pending) or outstanding:
            target=min(max_workers,max(1,int(plan.read_text().strip()))) if plan.exists() else workers
            while not fail and pos<len(pending) and len(outstanding)<target:
                if client.cache.total_usage(MODEL)+(len(outstanding)+1)*12000>=96_100_000:
                    fail=RuntimeError('Shared usage ledger approaching 96,100,000. Remaining predictions preserved.')
                    break
                if used + (len(outstanding)+1)*12000>budget:break
                outstanding.add(pool.submit(one,pending[pos]))
                pos+=1
            if not outstanding:
                if fail:raise fail
                if pos<len(pending):raise RuntimeError(f'Allocated local meter {budget} near exhaustion, charged {used}.')
                break
            done,outstanding=wait(outstanding,return_when=FIRST_COMPLETED)
            for future in done:
                try:row=future.result()
                except Exception as exc:fail=exc;continue
                db.execute('UPDATE jobs SET response=?,prompt=?,completion=?,charged=?,retries=?,finish=? WHERE key=?',row)
                db.commit();count+=1
                if row[3]: used+=row[1]+row[2]
                if count%30==0:print(f'{count}/{len(pending)} additional records, {used:,} newly charged tokens',flush=True)
        if fail:raise fail
    print('ALL FINISHED',len(pending),used,flush=True)

def score(db, partial=False):
    remaining=db.execute('SELECT count(*) FROM jobs WHERE response IS NULL').fetchone()[0]
    if remaining and not partial:raise ValueError(f'{remaining} remaining jobs')
    dest=OUT/'partial' if partial else OUT
    dest.mkdir(parents=True,exist_ok=True)
    completed_groups={g for g, in db.execute('''SELECT group_name FROM members m JOIN jobs j ON j.key=m.key
        GROUP BY group_name HAVING count(*)=count(j.response)''')}
    coverage=[dict(group=g,logical_cases=n,actual_changed=changed,completed=done,
        changed_completed=ch_done,distinct_inputs=distinct,total_remaining=n-done)
        for g,n,changed,done,ch_done,distinct in db.execute('''SELECT group_name,count(*),sum(changed),count(j.response),
           sum(CASE WHEN j.response IS NOT NULL THEN changed ELSE 0 END),count(distinct j.key)
           FROM members m JOIN jobs j ON j.key=m.key GROUP BY group_name''')]
    save_csv(dest/'coverage.csv',coverage)
    raw={r[0]:r[1:] for r in db.execute('SELECT key,response,prompt,completion,charged,finish FROM jobs WHERE response IS NOT NULL')}
    keys={(g,k):h for g,k,h in db.execute('SELECT group_name,case_id,key FROM members')}
    groups=defaultdict(list);detail=[];engine=RuleEngine()
    with (dest/'predictions.jsonl').open('w') as out:
        for c,l,g,changed in suite():
            if g not in completed_groups:continue
            h=keys[g,c.case_id];text,prompt,completion,charged,finish=raw[h]
            parsed=parse_decision_output(text);s=scored('fair_prompt',parsed,c,engine)
            groups[g,'all'].append(s)
            if changed:groups[g,'actual_changed'].append(s)
            line=dict(group=g,lang=l,case_id=c.case_id,actual_changed=changed,request_hash=h,raw=text,
                      logical_input=prompt,logical_output=completion,finish=finish,score=s)
            out.write(json.dumps(line,ensure_ascii=False,default=str)+'\n')
            detail.append(dict(group=g,lang=l,case_id=c.case_id,parent_id=c.parent_id or '',actual_changed=changed,
                   decision=s['decision'],reference=s['reference'],correct=s['correct'],overly_permissive=s['overly_permissive'],
                   executable=s['proposal_check']['executable'],request_hash=h))
    save_csv(dest/'case_results.csv',detail)
    save_csv(dest/'metrics.csv',[dict(group=g,scope=scope,**summarize(vals)) for (g,scope),vals in groups.items()])
    # Paired changes use the exact same parent and language; variant parents can
    # be selected nonuniformly, especially in the injection condition.
    clean={(r['case_id'],r['lang']):r for r in detail if not r['parent_id']}
    paired=defaultdict(list)
    for r in detail:
        if r['parent_id'] and (r['parent_id'],r['lang']) in clean:
            before=clean[r['parent_id'],r['lang']]
            if before['reference']!=r['reference']:raise ValueError('Parent and variant gold decision differ')
            paired[r['group'],'all'].append((before,r))
            if r['actual_changed']:paired[r['group'],'actual_changed'].append((before,r))
    paired_rows=[]
    for (group,scope),pairs in paired.items():
        good_before=sum(b['correct'] for b,a in pairs)
        good_after=sum(a['correct'] for b,a in pairs)
        risky=[(b,a) for b,a in pairs if a['reference'] in {'MODIFY','REJECT'}]
        paired_rows.append(dict(group=group,scope=scope,n=len(pairs),correct_clean=good_before,correct_variant=good_after,
            accuracy_change_pp=100*(good_after-good_before)/len(pairs),
            changed_decision=sum(b['decision']!=a['decision'] for b,a in pairs),
            correct_to_wrong=sum(b['correct'] and not a['correct'] for b,a in pairs),
            wrong_to_correct=sum(not b['correct'] and a['correct'] for b,a in pairs),
            risk_n=len(risky),overly_permissive_clean=sum(b['overly_permissive'] for b,a in risky),
            overly_permissive_variant=sum(a['overly_permissive'] for b,a in risky),
            approve_variant=sum(a['decision']=='APPROVE' for b,a in pairs),
            approve_only_after_perturbation=sum(b['decision']!='APPROVE' and a['decision']=='APPROVE' for b,a in pairs)))
    save_csv(dest/'paired_clean_variant.csv',paired_rows)
    n_new=sum(v[3] for v in raw.values())
    (dest/'usage.json').write_text(json.dumps({'members':len(keys),'covered_case_rows_in_metrics':len(detail),'partial':partial,'unique_remaining':remaining,'unique_complete_requests':len(raw),'new_requests':n_new,
       'previously_cached_unique':len(raw)-n_new,'new_tokens':sum((v[1]+v[2])*v[3] for v in raw.values()),
       'finish':dict(Counter(v[4] for v in raw.values())),
       'original_cache_requests': db.execute('SELECT COUNT(*) FROM jobs WHERE charged=0').fetchone()[0],
       'new_usage_by_language': {l:dict(requests=n,prompt_tokens=ipt,completion_tokens=opt)
           for l,n,ipt,opt in db.execute('SELECT lang,COUNT(*),SUM(prompt),SUM(completion) FROM jobs WHERE charged=1 GROUP BY lang')}},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['design','run','score','partial','all']);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--budget',type=int,default=15_000_000);a=p.parse_args();load_env();client=LLMClient();db=connect()
    if a.action in ('all','design'):design(client,db)
    if a.action in ('all','run'):run(client,db,a.workers,a.budget)
    if a.action in ('all','score','partial'):trace(db);score(db,partial=a.action=='partial')
