"""Score article retrieval for the frozen English and Chinese test applications."""
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

from experiments.authorization_v3.evaluate import fingerprint, records, save_csv
from experiments.authorization_v3.retrieval import rule_query
from experiments.eval_retrieval import score
from experiments.repair_20261201.retrieval_tokenizer_parity import BilingualBM25StopwordParity
from src.benchmark.schema import load_cases
from src.policy.constraints import default_table
from src.rag.hybrid import HybridRetriever, REG_DIR

DEST = Path('results/full_evaluation/transport_support')
BENCH = Path('data/benchmark/v1_2_1/cases.jsonl')


def archive(rows,file):
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_text(''.join(json.dumps(r,ensure_ascii=False,default=str)+'\n' for r in rows))


def retrieval():
    root=DEST/'retrieval'
    root.mkdir(parents=True, exist_ok=True)
    cases={c.case_id:c for c in load_cases(BENCH,split='test')}
    assert len(cases)==624
    table=default_table()
    paths=[BENCH,Path('data/constraints/constraints.yaml'),Path(__file__),
           Path('experiments/authorization_v3/retrieval.py'),Path('experiments/eval_retrieval.py'),
           Path('experiments/repair_20261201/retrieval_tokenizer_parity.py'),Path('src/rag/hybrid.py'),
           *sorted(REG_DIR.rglob('*.txt'))]
    metrics=[]
    counts=Counter()
    for lang in ('en','zh'):
        path=Path('recorded/transport_support/retrieval')/f'predicted_rules_{lang}.jsonl'
        paths.append(path)
        result={r['case_id']:r for r in records(path)}
        assert set(result)==set(cases)
        indexes=[HybridRetriever(lang=lang,mode='bm25')]
        if lang=='zh':
            indexes.append(BilingualBM25StopwordParity(lang))
        traces=[]
        for idx in indexes:
            name=idx.describe()
            @lru_cache(maxsize=None)
            def rank(query):
                return [(h.article_id,h.article.doc_id) for h in idx.retrieve(query,k=10)]
            grouped=defaultdict(list)
            for cid,case in cases.items():
                if case.gold.decision not in ('MODIFY','REJECT') or not case.gold.articles:
                    continue
                pred=result[cid];assert pred['reference']==case.gold.decision
                triggers=pred['returned_triggers']
                queries={'request_text':case.text(lang),
                         'predicted_rule_quote':rule_query(triggers,table,lang)}
                for source,query in queries.items():
                    hits=rank(query)
                    articles=[x for x,_ in hits]
                    vals=score(articles,set(case.gold.articles))
                    traces.append(dict(case_id=cid,lang=lang,index=name,query_type=source,
                                       predicted_triggers=triggers,reference=case.gold.articles,
                                       hits=hits,query=query,**vals))
                    grouped[source].append(vals)
                    counts.update((lang,name,source,doc) for _,doc in hits[:5])
            for source,scores in grouped.items():
                metrics.append(dict(lang=lang,index=name,articles_in_index=len(idx.articles),query_type=source,
                                    n=len(scores),**{k:mean(r[k] for r in scores) for k in scores[0]}))
        archive(traces,root/f'{lang}_rankings.jsonl')
    save_csv(root/'metrics.csv',metrics)
    save_csv(root/'top5_sources.csv',[dict(lang=l,index=i,query_type=s,document=d,hits=n)
              for (l,i,s,d),n in sorted(counts.items())])
    (root/'manifest.json').write_text(json.dumps({'inputs_sha256':{str(p):fingerprint(p) for p in paths},
        'scope':'Recover stored source IDs using clause text attached to predicted tags; separate from engine citations. '
                'Macro averages over every MODIFY/REJECT reference with at least one cited article.'},indent=2))
    print(metrics,flush=True)


if __name__ == '__main__':
    retrieval()
