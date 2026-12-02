"""Rank source clauses from applicant text or from the actually predicted rule triggers."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

from experiments.authorization_v3.evaluate import DATA, OUT, fingerprint, records, save_csv, unique_index
from experiments.common import ROOT
from experiments.eval_retrieval import score
from experiments.repair_20261201.retrieval_tokenizer_parity import BilingualBM25StopwordParity
from src.benchmark.schema import load_cases
from src.policy.constraints import default_table
from src.rag.hybrid import HybridRetriever, REG_DIR


def rule_query(trigger_ids, table, lang):
    parts = []
    for rule_id in trigger_ids:
        rule = table.by_id(rule_id)
        quote = rule.quote_en if lang == "en" else rule.quote_zh
        parts.append(f"{rule.name}. {quote} {rule.exemption}")
    return " ".join(parts) or "flight activity application approval controlled airspace"


def audit(group):
    lang = group.rsplit("_", 1)[-1]
    directory = OUT / "evaluation" / group
    predictions = directory / "predictions.jsonl"
    manifest = json.loads((directory / "manifest.json").read_text())
    expected = json.loads((OUT / "groups.json").read_text())[group]
    all_preds = records(predictions)
    full = unique_index([r for r in all_preds if r["method"] == "grounded"], expected)
    cases = {c.case_id: c for c in load_cases(DATA / "cases.jsonl")}
    table = default_table()
    retrievers = [HybridRetriever(lang=lang, mode="bm25")]
    if lang == "zh":
        retrievers.append(BilingualBM25StopwordParity(lang))
    group_scores = defaultdict(list)
    doc_counts = Counter()
    trace = []
    inventories = {}
    for retriever in retrievers:
        name = retriever.describe()
        inventories[name] = dict(articles=len(retriever.articles), parallel=getattr(retriever,"parallel_matches",None))
        @lru_cache(maxsize=None)
        def rank(query):
            return [(hit.article_id, hit.article.doc_id) for hit in retriever.retrieve(query, k=10)]
        for key in expected:
            c = cases[key]
            queries = {"request_text": c.text(lang),
                       "predicted_rule_quote": rule_query(full[key]["returned_triggers"], table, lang)}
            ranking = {q:rank(query) for q,query in queries.items()}
            if c.gold.decision not in ("MODIFY","REJECT") or not c.gold.articles:
                continue
            for source, hits in ranking.items():
                articles = [article for article, _ in hits]
                metrics = score(articles, set(c.gold.articles))
                group_scores[name, source].append(metrics)
                doc_counts.update((name,source,doc) for _,doc in hits[:5])
                trace.append(dict(case_id=key,lang=lang,index=name,query_type=source,
                                  predictions=full[key]["returned_triggers"], articles=articles,
                                  reference=c.gold.articles, **metrics))
    dest = directory / "retrieval"
    dest.mkdir(exist_ok=True)
    rows = [dict(group=group, index=name, query_type=source, n=len(metrics),
                 **{metric:mean(row[metric] for row in metrics) for metric in metrics[0]})
            for (name,source),metrics in group_scores.items()]
    save_csv(dest/"metrics.csv",rows)
    save_csv(dest/"top5_sources.csv",[dict(index=name,query_type=source,document=doc,hits=n)
                                      for (name,source,doc),n in sorted(doc_counts.items())])
    (dest/"rankings.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in trace))
    (dest/"manifest.json").write_text(json.dumps(dict(
        group=group, n_input=manifest["n"], index_sizes=inventories,
        prediction_sha256=fingerprint(predictions),
        code_sha256={p:fingerprint(ROOT / p) for p in (
            "experiments/authorization_v3/retrieval.py","experiments/repair_20261201/retrieval_tokenizer_parity.py",
            "experiments/repair_20261201/review_retrieval.py","experiments/eval_retrieval.py","src/rag/hybrid.py")},
        corpus_sha256={str(p.relative_to(ROOT)):fingerprint(p) for p in sorted(REG_DIR.rglob("*.txt"))},
        evaluation="Run both queries on all requests. Score MODIFY/REJECT reference cases with at least one source ID.",
        interpretation="The rule query includes the stored clause wording. Scores measure recovery of catalogue-mapped source articles. Retrieval is a diagnostic separate from direct decision citations.",
        route="Previously specified English monolingual BM25 and Chinese parallel-text BM25; original Chinese index included as a paired control."
    ),ensure_ascii=False,indent=2))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups",nargs="+",choices=("dev_en","test_en","test_zh"))
    for group in parser.parse_args().groups:
        print(json.dumps(audit(group)),flush=True)
