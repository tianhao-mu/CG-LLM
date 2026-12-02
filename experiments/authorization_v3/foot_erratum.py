"""Build the v1.2.1 textual erratum from immutable v1.2 source records."""
import csv
import os
import hashlib
import json
import re
import shutil
from tempfile import NamedTemporaryFile
from collections import Counter
from pathlib import Path

from experiments.common import ROOT
from src.benchmark.templates import FT_PER_M, altitude_values
from src.policy.facts import RequestFacts

SOURCE = ROOT/'data/benchmark/v1_2'
DEST = ROOT/'data/benchmark/v1_2_1'
RUN = ROOT/'results/authorization_v3'
FILES = ('cases','paraphrased','perturbed')
NUM = r'(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])'
UNITS = r'(?:\b(?:ft|feet|foot)\b|英尺)'
RANGE = re.compile(NUM + r'\s*(?:'+UNITS+r')?\s*(?:to|and|up to|through|至|到|[-–—~～])\s*' + NUM + r'\s*'+UNITS, re.I)
SINGLE = re.compile(NUM + r'\s*'+UNITS, re.I)


def replace_text(path, text):
    payload=text.encode('utf-8')
    if path.exists() and path.read_bytes()==payload:
        return
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(payload)
    os.replace(tmp.name,path)


def encode(path,data):
    replace_text(path,json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def csv_write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def corrected(text, low, high, old_low, old_high):
    # Work only within an explicit altitude in feet, preserving every other character.
    matches = list(RANGE.finditer(text)) if low else list(SINGLE.finditer(text))
    candidates=[]
    for m in matches:
        nums=tuple(float(s) for s in m.groups())
        original=(old_low,old_high) if low else (old_high,)
        target=(low,high) if low else (high,)
        if nums==target:
            candidates.append((text,original,target,m.group(),m.group()))
        elif nums==original:
            changed=m.group()
            for i in reversed(range(1,len(target)+1)):
                a,b=m.span(i)
                changed=changed[:a-m.start()]+str(target[i-1])+changed[b-m.start():]
            candidates.append((text[:m.start()]+changed+text[m.end():],nums,target,m.group(),changed))
    if len(candidates)!=1:
        raise ValueError(f'Expected one context-checked foot altitude for {old_low,old_high} -> {low,high}: {text}')
    return candidates[0]


def main():
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    source_hashes={x['file']:x['sha256'] for x in manifest['files']}
    for f in FILES:
        assert hashlib.sha256((SOURCE/f'{f}.jsonl').read_bytes()).hexdigest()==source_hashes[f]
    documents={}
    changed=[]
    ids_by_lang={l:set() for l in ('en','zh')}
    all_foot_counts=Counter()
    unresolved=[]
    fingerprints={}
    for f in FILES:
        result=[]
        for line in (SOURCE/f'{f}.jsonl').read_text().splitlines():
            r=json.loads(line)
            gold=r['gold']['facts']
            if r['style'].get('alt_unit')=='ft' and gold['altitude_max_m'] is not None:
                raw=RequestFacts.model_validate(gold)
                lo,hi=round((raw.altitude_min_m or 0)*FT_PER_M),round(raw.altitude_max_m*FT_PER_M)
                old_lo,old_hi=altitude_values(raw,'ft')
                if (round(lo/FT_PER_M,2),round(hi/FT_PER_M,2)) != (raw.altitude_min_m or 0,raw.altitude_max_m):
                    raise ValueError(f'Cannot recover rendered foot quantities: {r["case_id"]}')
                for lang in ('en','zh'):
                    before=r['texts'][lang]
                    all_foot_counts[f,lang]+=1
                    try:
                        updated,_,_,snippet,new_snippet=corrected(before,lo,hi,old_lo,old_hi)
                    except ValueError as error:
                        unresolved.append((f,r['case_id'],lang,old_lo,old_hi,lo,hi,str(error)))
                        continue
                    if updated!=before:
                        r['texts'][lang]=updated
                        ids_by_lang[lang].add(r['case_id'])
                        changed.append({'file':f,'split':r['split'],'case_id':r['case_id'],'parent_id':r.get('parent_id') or r['case_id'],
                              'variant':r.get('perturbation') or 'clean','lang':lang,'before_ft_expression':snippet,
                              'after_ft_expression':new_snippet,'old_min_ft':old_lo,'old_max_ft':old_hi,
                              'new_min_ft':lo,'new_max_ft':hi,'reference_min_m':raw.altitude_min_m,'reference_max_m':raw.altitude_max_m})
            original=json.loads(line)
            if r!=original:
                assert {k:v for k,v in r.items() if k!='texts'}=={k:v for k,v in original.items() if k!='texts'}
                result.append(json.dumps(r,ensure_ascii=False,separators=(',',':')))
            else:result.append(line)
        documents[f]=result
    if unresolved:
        for row in unresolved: print('UNRESOLVED',row)
        raise ValueError(f'{len(unresolved)} remaining text variants with unverified altitude')
    DEST.mkdir(parents=True,exist_ok=True)
    for f,records in documents.items():
        out=DEST/f'{f}.jsonl'
        replace_text(out,'\n'.join(records)+'\n')
        fingerprints[f]=hashlib.sha256(out.read_bytes()).hexdigest()
    # Re-evaluate every case and independently check that only numbers changed in the text.
    from src.benchmark.schema import Case
    from src.pipelines.base import engine_label
    from src.policy.engine import RuleEngine
    engine=RuleEngine()
    validated=Counter()
    for name in FILES:
        original_lines=(SOURCE/f'{name}.jsonl').read_text().splitlines()
        for old_line,new_line in zip(original_lines,documents[name],strict=True):
            old,new=json.loads(old_line),json.loads(new_line)
            for lang in ('en','zh'):
                assert re.sub(r'\d+', '#', old['texts'][lang]) == re.sub(r'\d+', '#', new['texts'][lang])
                validated['changed_'+lang] += old['texts'][lang]!=new['texts'][lang]
            current=Case.model_validate(new)
            outcome=engine.evaluate(current.gold.request_facts(),current.context)
            assert engine_label(outcome.decision)==current.gold.decision
            assert set(outcome.trigger_ids)==set(current.gold.trigger_ids)
            validated['engine_decision_and_trigger_sets_preserved']+=1
    encode(DEST/'validation.json',dict(validated))
    csv_write(DEST/'foot_corrections.csv',changed)
    detail_counts=Counter((r['file'],r['split'],r['variant'],r['lang']) for r in changed)
    from experiments.authorization_v3.extract import groups as primary_groups
    from experiments.authorization_v3.compare import planned as baseline_groups
    specs={}
    for name,reconstruct in [('groups.json',primary_groups),('baseline_groups.json',baseline_groups)]:
        saved=RUN/name
        specs[name]=json.loads(saved.read_text()) if saved.exists() else {
            group:[case.case_id for case in cases] for group,cases in reconstruct().items()}
    groups={name:{g:[k for k in ids if k in ids_by_lang[g.rsplit('_',1)[1]]] for g,ids in design.items()} for name,design in specs.items()}
    encode(DEST/'affected_experiment_groups.json',groups)
    by_parent={r['case_id']:r for r in map(json.loads,documents['cases'])}
    actual=[]
    for f in ('perturbed','paraphrased'):
        for r in map(json.loads,documents[f]):
            for lang in ('en','zh'):
                actual.append({'case_id':r['case_id'],'parent_id':r['parent_id'],'perturbation':r['perturbation'],'lang':lang,
                               'actual_changed':r['texts'][lang]!=by_parent[r['parent_id']]['texts'][lang]})
    origin_flags={(r['case_id'],r['lang']):r['actual_changed'] for r in csv.DictReader((SOURCE/'actual_changed_flags.csv').open(encoding='utf-8-sig'))}
    changed_variant_flags=sum(str(r['actual_changed'])!=origin_flags[r['case_id'],r['lang']] for r in actual)
    if changed_variant_flags:
        csv_write(DEST/'actual_changed_flags.csv',actual)
    else:
        shutil.copyfile(SOURCE/'actual_changed_flags.csv',DEST/'actual_changed_flags.csv')
    stats={'version':'v1.2.1','source_version':'v1.2','change':'Only whole-foot height numbers in application text are corrected.',
        'raw_reference_facts_decisions_splits_and_context_unchanged':True,'n_records':sum(len(r) for r in documents.values()),
        'n_changed_records':len(set(x['case_id'] for x in changed)),'n_changed_texts':len(changed),
        'changes':[{'file':f,'split':s,'variant':v,'lang':l,'n':n} for (f,s,v,l),n in sorted(detail_counts.items())],
        'variant_actually_changed_flag_updates':changed_variant_flags,'source_sha256':source_hashes,'sha256':fingerprints,
        'files':[{'file':name,'n':len(documents[name]),'sha256':fingerprints[name]} for name in FILES]}
    encode(DEST/'manifest.json',stats)
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    print('affected frozen groups', {m:{k:len(v) for k,v in g.items()} for m,g in groups.items()})


if __name__=='__main__':
    main()
