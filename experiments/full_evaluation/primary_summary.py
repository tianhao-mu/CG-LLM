"""Case-paired estimates for the frozen simulation study. Repeat rows stay in their case cluster."""
from collections import Counter,defaultdict
from dataclasses import asdict
import hashlib
import json
from statistics import mean

import numpy as np
from scipy.stats import binomtest
from experiments.authorization_v3.evaluate import records,save_csv,summarize,wilson
from experiments.full_evaluation.primary import OUT, DATA, PROTOCOLS
from experiments.common import ROOT
from src.benchmark.schema import load_cases

DEST=OUT.parent/'summary'
BOOT=2000
SEED=20261201
LABELS=['APPROVE','MODIFY','REJECT','ESCALATE','INVALID']

def stat_line(label,envelopes,default_wilson=True):
    rows=[r['score'] for r in envelopes]
    s=summarize(rows)
    if not default_wilson:
        for k in ('accuracy_ci_low','accuracy_ci_high','upr_ci_low','upr_ci_high'):s[k]=None
    total=lambda r: sum(c['prompt_tokens']+c['completion_tokens'] for c in r['calls'])
    times=np.array([sum(c['latency_s'] for c in r['calls']) for r in envelopes])
    bycase=defaultdict(list)
    for r in rows:bycase[r['case_id']].append(r)
    return dict(group=label,case_clusters=len(bycase),**s,
                decision_consistent=sum(len(set(r['decision'] for r in rr))==1 for rr in bycase.values()),
                repeated_cases=sum(len(rr)>1 for rr in bycase.values()),
                calls=sum(len(r['calls']) for r in envelopes),
                tokens=sum(total(r) for r in envelopes),mean_tokens=mean(total(r) for r in envelopes),
                mean_calls=mean(len(r['calls']) for r in envelopes),
                recorded_model_s_mean=float(times.mean()),recorded_model_s_p95=float(np.percentile(times,95)),
                format_length_limits=(sum(c.get('finish_reason')=='length' for r in envelopes for c in r['calls'])
                    if all('finish_reason' in c for r in envelopes for c in r['calls']) else None))

def case_data(env):
    by_id=defaultdict(list)
    for r in env:by_id[r['score']['case_id']].append(r['score'])
    return by_id

def numerators(rows):
    risk=lambda r:r['reference'] in ('MODIFY','REJECT')
    decisive=lambda r:r['reference'] in LABELS[:3]
    return [[sum(r['correct'] for r in rows),len(rows)],
            [sum(r['overly_permissive'] for r in rows),sum(map(risk,rows))],
            [sum(decisive(r) and r['decision'] in LABELS[:3] for r in rows),sum(map(decisive,rows))],
            [sum(r['eligible_for_modification'] and r['proposal_check']['executable'] for r in rows),
             sum(r['eligible_for_modification'] for r in rows)]]

def intervals(a, comparison=None):
    # The benchmark fixes its recipe mix. Resample cases within each recipe and keep
    # the three replies together. Both arms receive identical bootstrap indices.
    a=case_data(a)
    b=case_data(comparison) if comparison is not None else None
    keys=sorted(a)
    if b is not None:
        assert set(a)==set(b)
    strata=defaultdict(list)
    for i,k in enumerate(keys):strata[a[k][0]['recipe']].append(i)
    rng=np.random.default_rng(SEED)
    idx=np.concatenate([rng.choice(ii,size=(BOOT,len(ii)),replace=True) for ii in strata.values()],axis=1)
    def reduce(data):
        mat=np.array([numerators(data[k]) for k in keys],dtype=float)
        sums=mat.sum(axis=0)
        sample=mat[idx].sum(axis=1)
        return sums[:,0]/sums[:,1],sample[:,:,0]/sample[:,:,1]
    point,vals=reduce(a)
    if b is not None:
        other,ov=reduce(b)
        point=point-other
        vals=vals-ov
    ci=np.percentile(vals,[2.5,97.5],axis=0)
    return [dict(metric=metric,estimate=x,lower=lo,upper=hi,case_clusters=len(keys),resamples=BOOT)
            for metric,x,lo,hi in zip(('accuracy','upr','coverage','executable_yield'),point,ci[0],ci[1])]

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    cases=load_cases(DATA,split='test')
    complete={}
    coverage=[]
    confusion=[]
    metrics=[]
    for p in PROTOCOLS:
        path=OUT/(p.label+'.jsonl')
        runs=records(path) if path.exists() else []
        expected={c.case_id for c in cases[::p.stride]}
        ids=[r['score']['case_id'] for r in runs]
        assert len(set(ids))==len(ids) and set(ids)<=expected
        coverage.append(dict(protocol=p.label,expected=len(expected),finished=len(ids),complete=len(ids)==len(expected),model=p.model,
                             cap=p.cap,temperature=p.temp,effort='high' if p.effort else 'low',repeat=p.repeat))
        if set(ids)!=expected:continue
        complete[p.label]=runs
        metrics.append(stat_line(p.label,runs))
        count=Counter((r['score']['reference'],r['score']['decision']) for r in runs)
        for ref in LABELS[:4]:
            for label in LABELS:confusion.append(dict(group=p.label,reference=ref,predicted=label,n=count[ref,label]))
    tests=[]
    ci=[]
    for arm in ('final','fair'):
        if arm+'_r0' not in complete:continue
        byid=sorted(complete[arm+'_r0'],key=lambda r:next(i for i,c in enumerate(cases) if c.case_id==r['score']['case_id']))
        for stride,tag in [(4,'T0_paired156'),(8,'T0_paired78')]:
            metrics.append(stat_line(arm+'_'+tag,byid[::stride]))
        if all(arm+'_r'+str(i) in complete for i in range(3)):
            env=sum((complete[arm+'_r'+str(i)] for i in range(3)),[])
            name=arm+'_3repeats'
            complete[name]=env
            metrics.append(stat_line(name,env,False))
            ci.extend(dict(group=name,**d) for d in intervals(env))
    if 'final_3repeats' in complete and 'fair_3repeats' in complete:
        ci.extend(dict(group='final_minus_fair_3repeats',**d) for d in intervals(complete['final_3repeats'],complete['fair_3repeats']))
    for name,arm in complete.items():
        if name in ('final_r0','oracle_r0') or not name.endswith('_r0'):continue
        x=case_data(complete['final_r0']);y=case_data(arm)
        wins=sum(x[k][0]['correct'] and not y[k][0]['correct'] for k in x)
        losses=sum(not x[k][0]['correct'] and y[k][0]['correct'] for k in x)
        tests.append(dict(full='final_r0',comparator=name,n=len(x),final_only_correct=wins,other_only_correct=losses,
                          exact_mcnemar_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.))
    save_csv(DEST/'primary_coverage.csv',coverage);save_csv(DEST/'primary_metrics.csv',metrics)
    save_csv(DEST/'paired_intervals.csv',ci);save_csv(DEST/'paired_first_run.csv',tests)
    save_csv(DEST/'confusion_matrices.csv',confusion)
    inputs=[DATA,DATA.with_name('paraphrased.jsonl'),DATA.with_name('perturbed.jsonl'),ROOT/'src/pipelines/policy_sensitive_authorization.py',
            ROOT/'src/policy/engine.py',ROOT/'src/policy/modification.py',ROOT/'experiments/repair_20261201/fair_baselines.py',
            ROOT/'experiments/full_evaluation/primary.py']
    (DEST/'protocol.json').write_text(json.dumps(dict(benchmark='v1.2.1',glm53_meter_origin=46318227,new_suite_meter_origin=58733913,
        protocols=[asdict(p) for p in PROTOCOLS],hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        bootstraps=BOOT,seed_for_case_bootstrap=SEED,
        single_ci='Wilson 95%',multiple_ci='fixed recipe mix, paired cluster bootstrap at distinct clean application; percentile limits; boundary events also have single-run Wilson intervals',
        blind_inputs='Only the named oracle sees reference facts before predicting. All other methods receive text and allowed authority records. Benchmark labels are simulator-derived.',
        language='Chinese typo and paraphrase files contain no edited texts; retain paired counts and label as unchanged.',
        inference='Temperature/effort/second-model strata follow original benchmark file order before applying stride. Repeat index selects a fresh API response at identical settings; no provider seed sent.',
        react_extended='Original tool agent on full 624 at original cap. Extra stronger full policy tool agent on same systematic 156 subset as method transfer and temperature.',
        effort='Both high and its matched low control use 6144 max output tokens at every stage.', cache='Exact request reuse and new calls; each replicate has its own cache key.'),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
