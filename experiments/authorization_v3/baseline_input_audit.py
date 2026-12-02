"""Reconstruct captured inference requests offline, deny label access and match saved responses."""
import hashlib
import json
import sqlite3
from collections import Counter

from experiments.authorization_v3.ablate import Application
from experiments.authorization_v3.baseline import PromptCheckedBaseline
from experiments.authorization_v3.baseline_dev import DATA, MODEL, OUTPUT, rows, save
from experiments.authorization_v3.baseline_geometry_pair import GEOMETRY, TEST
from experiments.authorization_v3.evaluate import OUT
from experiments.authorization_v3.footprint_baseline import GeometryAssisted
from experiments.repair_20261201.fair_baselines import FairBaseline
from src.benchmark.schema import load_cases
from src.llm.cache import cache_key
from src.llm.providers import DEFAULT_CACHE, load_registry
from src.pipelines.base import RunContext
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever


class Captured(Exception):
    pass


class LocalCapture:
    def chat(self, model, messages, **options):
        # Interrupt before any response. This class has no network or inference implementation.
        self.messages = messages
        self.options = options
        raise Captured


def render(arm, rc, app, collector):
    try:
        arm(rc,completion_cap=2048).decide(app,repeat=0)
    except Captured:
        return json.dumps(collector.messages, ensure_ascii=False),collector.messages,collector.options
    raise ValueError('Model request not observed')


def main():
    collector=LocalCapture()
    conn=sqlite3.connect(DEFAULT_CACHE.as_uri()+'?mode=ro',uri=True)
    spec=load_registry()[MODEL]
    rc=RunContext(client=collector,model=MODEL,engine=RuleEngine(),retriever=HybridRetriever(lang='en',mode='bm25'))
    cases=load_cases(DATA)
    constrained_ids={r['case_id'] for r in rows(TEST)}|{c.case_id for c in cases if c.split=='dev'}
    geo_ids={k for split in ('dev','test') for k in json.loads((GEOMETRY/f'{split}_en_ids.json').read_text())}
    inventory={}
    for method, sources, ids in [
        (FairBaseline, [OUT/'baselines/dev_en.jsonl',OUT/'baselines/test_en.jsonl'],{c.case_id for c in cases}),
        (PromptCheckedBaseline,[OUTPUT/'cases.jsonl',TEST],constrained_ids),
        (GeometryAssisted,[GEOMETRY/'dev_en.jsonl',GEOMETRY/'test_en.jsonl'],geo_ids)]:
        archived={r['case_id']:r for src in sources for r in rows(src)}
        counts=Counter()
        stream=hashlib.sha256()
        for c in cases:
            if c.case_id not in ids: continue
            visible=Application('en',c.text('en'),c.context)
            raw,messages,info=render(method,rc,c,collector)
            limited,_,_=render(method,rc,visible,collector)
            counts['cases']+=1
            counts['identical_to_public_only_input']+=limited==raw
            counts['contains_literal_case_id']+=c.case_id in raw
            counts['contains_literal_recipe']+=c.recipe in raw
            counts['contains_answer_or_report_field']+=any(s in raw for s in (
                'gold_decision','reference_triggers','diagnostic_fields','scenario_fields','pre_escalation_decision',
                'Engine verification report:', 'acceptable_decisions', 'gold_facts'))
            if raw!=limited or c.case_id in raw or c.recipe in raw:
                raise ValueError(f'Withheld field alters or appears in input for {method.name} {c.case_id}')
            stream.update((c.case_id+raw).encode())
            ext=spec.thinking_param or {}
            key=cache_key(provider=spec.provider,model=spec.model,messages=messages,temperature=info['temperature'],
                    max_tokens=info['max_tokens'],json_mode=bool(info['json_mode'] and spec.json_mode),
                    thinking=info['thinking'],sample_idx=info['sample_idx'],cache_version=2,
                    base_url=spec.base_url.rstrip('/'),extra_body=ext,seed=None)
            if c.case_id not in archived: continue
            rec=archived[c.case_id]
            expected=rec['raw'] if 'raw' in rec else rec['llm_calls'][0]['response_text']
            payload=conn.execute('SELECT payload FROM responses WHERE key=?',(key,)).fetchone()
            counts['archived_prediction_available']+=1
            if payload and json.loads(payload[0])['text']==expected:
                counts['exact_request_cache_response_matches_archived_prediction']+=1
            else:
                raise ValueError(f'Archived response did not match reconstructed full request: {method.name} {c.case_id}')
        counts=dict(counts)
        if counts['contains_answer_or_report_field']:
            raise ValueError(f'Unexpected report field in {method.name}')
        counts['aggregate_request_sha256']=stream.hexdigest()
        inventory[method.name]=counts
    save(OUTPUT/'prompt_input_audit.json',inventory)
    print(json.dumps(inventory,indent=2))


if __name__=='__main__':
    main()
