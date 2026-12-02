"""Match frozen prompt-only and footprint-assisted predictions on identical 78-case samples."""
import argparse
import json
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from scipy.stats import binomtest

from experiments.authorization_v3.baseline import PromptCheckedBaseline
from experiments.authorization_v3.baseline_dev import DATA, LIMIT, MODEL, OUTPUT, metrics, rows, save
from experiments.authorization_v3.evaluate import OUT, fingerprint, save_csv, scored, unique_index
from experiments.common import load_env
from src.benchmark.schema import load_cases
from src.llm.providers import LLMClient
from src.pipelines.base import RunContext
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever

GEOMETRY = OUT / 'geometry_control'
TEST = OUTPUT / 'checked_test78.jsonl'


def selected(split):
    route = GEOMETRY / f'{split}_en_ids.json'
    ids = json.loads(route.read_text())
    if len(ids) != 78 or len(set(ids)) != 78:
        raise ValueError(f'Incomplete or duplicate {split} manifest')
    source = {c.case_id:c for c in load_cases(DATA, split=split)}
    picked = [source[k] for k in ids]
    if set(Counter(c.recipe for c in picked).values()) != {2}:
        raise ValueError('Expected exactly two cases per scenario family')
    return picked


def new_tokens(records):
    return sum(call['prompt_tokens'] + call['completion_tokens']
               for row in records for call in row['llm_calls'] if not call['cached'])


def run_test():
    load_env()
    cases = selected('test')
    past_dev = rows(OUTPUT / 'cases.jsonl')
    if not (OUTPUT / 'summary.json').exists() or len({r['case_id'] for r in past_dev if not r['error']}) != 156:
        raise RuntimeError('Await completed development comparison before running matched test.')
    past = rows(TEST)
    done = unique_index([r for r in past if not r['error']])
    if not done.keys() <= {c.case_id for c in cases}:
        raise ValueError('Unexpected tests in paired subset')
    used = new_tokens(past_dev) + new_tokens(past)
    client = LLMClient()
    rc = RunContext(client=client, model=MODEL, engine=RuleEngine(),
                    retriever=HybridRetriever(lang='en', mode='bm25'))
    queue = iter(c for c in cases if c.case_id not in done)
    with TEST.open('a') as output, ThreadPoolExecutor(3) as pool:
        active = {}
        def submit():
            case = next(queue, None)
            if case is None:
                return
            if used + (len(active)+1) * 13000 >= LIMIT:
                raise RuntimeError('Subtask budget reserve reached')
            job = pool.submit(PromptCheckedBaseline(rc, completion_cap=2048).run, case)
            active[job] = case.case_id
        for _ in range(3):
            submit()
        while active:
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for job in completed:
                expected = active.pop(job)
                record = job.result()
                if record['case_id'] != expected:
                    raise ValueError('Case mismatch')
                output.write(json.dumps(record, ensure_ascii=False, default=str)+'\n')
                output.flush()
                if record['error']:
                    raise RuntimeError(record['error'])
                used += new_tokens([record])
                done[expected] = record
                if len(done) % 20 == 0:
                    print('matched test',len(done),'of',len(cases), 'cumulative development and test tokens',used,flush=True)
                submit()
    print('Matched test complete', len(done), used, flush=True)


def compare():
    results = {}
    flips = []
    per_recipe = []
    engine = RuleEngine()
    for split in ('dev','test'):
        cases = selected(split)
        geo_path = GEOMETRY / f'{split}_en.jsonl'
        prompt_path = OUTPUT/'cases.jsonl' if split == 'dev' else TEST
        ids = {c.case_id for c in cases}
        prompt = unique_index([r for r in rows(prompt_path) if not r['error'] and r['case_id'] in ids], ids)
        geo = unique_index(rows(geo_path), ids)
        matched = {}
        for arm, records in [('prompt_only',prompt),('with_measurements',geo)]:
            paired = [scored(arm, records[c.case_id], c, engine) for c in cases]
            matched[arm] = paired
            for recipe in sorted({c.recipe for c in cases}):
                selected_cases = [c for c in cases if c.recipe == recipe]
                per_recipe.append({'split':split, 'method':arm, 'recipe':recipe, **metrics(records, selected_cases, engine)})
        summary = {arm:metrics(recs,cases,engine) for arm, recs in [('prompt_only',prompt),('with_measurements',geo)]}
        diffs = {}
        for key, elig, fn in [('correct',lambda r:True,lambda r:r['correct']),
                              ('overly_permissive',lambda r:r['reference'] in ('MODIFY','REJECT'),lambda r:r['overly_permissive']),
                              ('executable',lambda r:r['eligible_for_modification'],lambda r:r['proposal_check']['executable'])]:
            pairs = Counter((bool(fn(a)),bool(fn(b))) for a,b in zip(*matched.values()) if elig(a))
            prompt_only,geo_only = pairs[True,False], pairs[False,True]
            changes = prompt_only + geo_only
            diffs[key] = {'prompt_only_positive':prompt_only,'geometry_only_positive':geo_only,
                          'net_geometry_minus_prompt':geo_only - prompt_only,
                          'exact_two_sided_p':binomtest(geo_only,changes,.5).pvalue if changes else 1.0}
        for p,g in zip(*matched.values()):
            if p['case_id'] != g['case_id']:
                raise ValueError('Unmatched IDs')
            pe,ge = p['proposal_check']['executable'], g['proposal_check']['executable']
            if p['decision']==g['decision'] and (not p['eligible_for_modification'] or pe==ge):
                continue
            flips.append({'split':split, 'case_id':p['case_id'], 'recipe':p['recipe'], 'reference':p['reference'],
                          'prompt':p['decision'], 'geometry':g['decision'],'eligible':p['eligible_for_modification'],
                          'prompt_executable':pe,'geometry_executable':ge})
        summary['paired_changes'] = diffs
        summary['input_hashes'] = {path.name:fingerprint(path) for path in [GEOMETRY/f'{split}_en_ids.json',geo_path,prompt_path]}
        results[split]=summary
    tests=rows(TEST)
    results['this_subtask_new_tokens'] = {'dev_156':new_tokens(rows(OUTPUT/'cases.jsonl')), 'prompt_test_78':new_tokens(tests),
                                       'test_cache_hits':sum(c['cached'] for r in tests for c in r['llm_calls'])}
    save(OUTPUT/'geometry_matched.json',results)
    save_csv(OUTPUT/'geometry_changes.csv',flips)
    save_csv(OUTPUT/'geometry_recipes.csv',per_recipe)
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['test','score'])
    action=parser.parse_args().action
    run_test() if action=='test' else compare()
