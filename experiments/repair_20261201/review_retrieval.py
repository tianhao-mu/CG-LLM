"""Versioned review-input repair and retrieval/citation audit (2026-12-01).

No gold values enter prediction. Reused test results are post-hoc sensitivity
analyses, not a new independent confirmation. Original artifacts stay intact.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from experiments.common import load_env
from experiments.eval_retrieval import queries, score
from src.benchmark.schema import load_cases
from src.eval.metrics import accuracy, unsafe_permissive_rate, escalation_stats, citation_stats
from src.llm.providers import LLMClient
from src.pipelines.base import RunContext, engine_label
from src.pipelines.cgllm import CGLLM, _corrections
from src.pipelines.parsing import extract_json, normalize_articles, normalize_decision, parse_facts
from src.pipelines.prompts import extract_messages, review_messages
from src.policy.constraints import default_table
from src.policy.engine import RuleEngine
from src.policy.facts import RequestFacts
from src.rag.articles import load_corpus
from src.rag.hybrid import HybridRetriever, REG_DIR, tokenize

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/repair_20261201/review_retrieval"
BENCH = ROOT / "data/benchmark/v1/cases.jsonl"


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def write_json(p, data):
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False, default=str)+"\n" for r in rows))


class BilingualBM25(HybridRetriever):
    """Join already-existing parallel article text by ID; never see case labels.

    Both query and index use the same lower-cased mixed-language tokenizer.
    No query-specific tuning, relevance annotations, or new translations.
    """
    def __init__(self, lang):
        super().__init__(lang=lang, mode="bm25")
        parallel = {a.article_id: a for a in load_corpus(REG_DIR, "zh" if lang == "en" else "en")}
        self.parallel_matches = sum(a.article_id in parallel for a in self.articles)
        self.bm25 = BM25Okapi([self.mixed(a.text + "\n" + (parallel[a.article_id].text if a.article_id in parallel else ""))
                               for a in self.articles])

    @staticmethod
    def mixed(text):
        return [t.lower() for t in tokenize(text, "zh")]

    def _bm25_rank(self, query, n):
        scores = self.bm25.get_scores(self.mixed(query))
        return [int(i) for i in np.argsort(-scores, kind="stable")[:n] if scores[i] > 0]

    def describe(self):
        return "bilingual_parallel_bm25_v1"


def runtime_contract():
    """Complete operational catalogue, with effects and exceptions, no gold."""
    table = default_table()
    lines = []
    for c in table.constraints:
        line = f"{c.id}: {c.name}; effects={json.dumps(c.effect)}"
        if c.params:
            line += f"; parameters={json.dumps(c.params)}"
        if c.exemption:
            line += f"; exception={c.exemption}"
        lines.append(line)
    m = table.minima
    return ("Runtime policy catalogue (the assessment policy, including local operating choices):\n" + "\n".join(lines)
            + f"\nSeparation minima: H={m.horizontal_m}m, V={m.vertical_m}m, T={m.temporal_min}min; "
            + f"advisory factor={m.advisory_factor}. Geometric MODIFY requires a verified feasible alternative; "
            + "failed bounded search means REJECT. Assess the submitted operation under this policy. "
            + "Suggestions to obtain new clearance or resubmit a different task do not reverse the current decision. "
            + "Do not infer paid commercial status from photography, surveying, or company names; retain null if unstated. "
            + "Review extracted facts against the application; legal noncompliance is not an extraction error. "
            + "The supplied authority submission time is available even if absent from the applicant's prose. "
            + "Use the supplied spatial assessments and exceptions, rather than guessing location from mission names. "
            + "If there is a genuine decision-relevant factual error or inconsistent rule application, report it; "
            + "the consistency gate remains active. Cite only the provided source IDs. Keep explanation to 3 sentences.")


def evidence_for(engine_record, lang):
    retr = HybridRetriever(lang=lang, mode="bm25")
    table = default_table()
    ids = list(engine_record.get("articles", []))
    parts = []
    for t in engine_record.get("triggers", []):
        c = table.by_id(t["constraint_id"])
        parts.append(f"{c.name}. {c.quote_en if lang == 'en' else c.quote_zh} {c.exemption}")
    q = " ".join(parts) or "flight activity application approval controlled airspace"
    for h in retr.retrieve(q, k=5):
        if h.article_id not in ids:
            ids.append(h.article_id)
    ids = ids[:max(5, len(engine_record.get("articles", [])))]
    arts = [retr.get(i) for i in ids]
    return [a for a in arts if a]


def repaired_messages(case, record, lang):
    arts = evidence_for(record["engine"], lang)
    # Original 700-character excerpts and original retrieval are preserved to
    # isolate policy/context repair from independent retrieval improvements.
    excerpts = "\n\n".join(f"{a.header()}\n{a.text[:700]}" for a in arts)
    messages = review_messages(case, lang, record["facts"], json.dumps(record["engine"], ensure_ascii=False), excerpts)
    messages[0]["content"] += "\n\n" + runtime_contract()
    messages[1]["content"] += f"\nAuthority submission time: {case.context.submitted_at.isoformat()}"
    messages[1]["content"] += "\nDerived operational applicability (verify input facts, retain the stated policy): " + json.dumps(applicability_trace(record["facts"]))
    return messages, [a.article_id for a in arts]


def applicability_trace(facts):
    """Expose the existing engine's effective class and qualification scope.

    This is derived from extracted facts and src/policy/engine.py's predicates,
    not from reference facts, expected decisions, or scenario identifiers.
    """
    f = RequestFacts.model_validate(facts)
    cls = f.effective_class
    heavy = cls in ("small", "medium", "large")
    agri = f.purpose == "agriculture"
    agri_exempt = agri and cls in ("micro", "light", "small", "medium")
    applicable = {"real_name_registered": True,
                  "operation_certificate": cls != "micro" and f.operator_type != "individual" and not agri_exempt,
                  "liability_insurance": bool(f.commercial or heavy),
                  "pilot_license": heavy,
                  "airworthiness_certificate": cls in ("medium", "large"),
                  "survey_qualification": f.purpose == "surveying"}
    return {"effective_aircraft_class": cls,
            "classification_policy": "MTOW: micro <0.25kg; light <=7kg; small <=25kg; medium <=150kg; large >150kg",
            "credentials_required": [k for k,v in applicable.items() if v],
            "credentials_not_applicable": [k for k,v in applicable.items() if not v],
            "pilot_agricultural_certificate_alternative": bool(heavy and agri),
            "agricultural_operator_certificate_exemption": agri_exempt}


def evaluate_record(record, obj, engine, case):
    """Exactly the original decision-disagreement gate; no removal of review."""
    out = copy.deepcopy(record)
    label = out["pre_escalation_decision"]
    if obj is None:
        out["review_repair_parse_error"] = True
        out["decision"] = "ESCALATE"  # explicit failure handling, not silent approval
        return out
    facts = RequestFacts.model_validate(out["facts"])
    corrections = _corrections(obj.get("extraction_errors"), facts)
    review = {"decision": normalize_decision(obj.get("decision")), "corrections": corrections,
              "cited_articles": normalize_articles(obj.get("cited_articles")),
              "explanation": str(obj.get("explanation", "")), "confidence": obj.get("confidence")}
    if corrections:
        review["corrected_decision"] = engine_label(engine.evaluate(facts.model_copy(update=corrections), case.context).decision)
    reasons = []
    if review["decision"] not in (None, label):
        reasons.append("reviewer_decision")
    if review.get("corrected_decision") not in (None, label):
        reasons.append("fact_correction")
    if review["decision"] is None:
        reasons.append("invalid_review_decision")
    review["escalation_reasons"] = reasons
    out.update(review=review, decision="ESCALATE" if reasons else label, explanation=review["explanation"])
    out["cited_articles"] = list(dict.fromkeys(record["engine"].get("articles", [])+review["cited_articles"]))
    return out


def run_review(split, limit=None, workers=2):
    load_env()
    client = LLMClient()
    engine = RuleEngine()
    cases = load_cases(BENCH, split=split)
    if split == "dev":
        # Fixed, label-independent one-case-per-recipe development smoke set.
        selected = {}
        for c in sorted(cases,key=lambda c:c.case_id): selected.setdefault(c.recipe,c)
        cases = list(selected.values())
    if limit:
        # Deterministic order; limit only for infrastructure smoke tests.
        cases = cases[:limit]
    main = {r["case_id"]: r for r in read_jsonl(ROOT / "results/raw/main/glm-5.3-flash/cgllm__en__T0.jsonl") if r["repeat"] == 0}
    old_dev = {r["case_id"]:r for r in read_jsonl(OUT/"review_repair_dev.jsonl")} if (OUT/"review_repair_dev.jsonl").exists() else {}
    p = OUT / f"review_repair_v2_{split}.jsonl"
    done = {r["case_id"] for r in read_jsonl(p)} if p.exists() else set()
    records = []
    def one(case):
        old = main.get(case.case_id) if split == "test" else old_dev.get(case.case_id)
        extraction_response = None
        if old is None:
            extraction_response = client.chat("glm-5.3-flash", extract_messages(case, "en"), json_mode=True, temperature=0, sample_idx=0)
            facts, warnings = parse_facts(extract_json(extraction_response.text))
            d = engine.evaluate(facts, case.context)
            label = engine_label(d.decision)
            old = {"case_id": case.case_id, "split": split, "recipe": case.recipe, "repeat": 0,
                   "gold_decision": case.gold.decision, "facts": facts.to_json_dict(), "engine": d.to_dict(),
                   "pre_escalation_decision": label, "decision": label, "extract_warnings": warnings}
        if old["pre_escalation_decision"] == "ESCALATE":
            out = copy.deepcopy(old)
            out["review_repair_skipped_missing"] = True
        else:
            messages, provided = repaired_messages(case, old, "en")
            response = client.chat("glm-5.3-flash", messages, json_mode=True, temperature=0, sample_idx=0)
            out = evaluate_record(old, extract_json(response.text), engine, case)
            out["review_repair_raw"] = response.to_dict()
            out["review_provided_articles"] = provided
        out["method"] = "cgllm_review_runtime_context_v2"
        if extraction_response:
            out["dev_extraction_response"] = extraction_response.to_dict()
        return out
    with ThreadPoolExecutor(max_workers=workers) as pool, p.open("a") as f:
        futures = {pool.submit(one,c): c for c in cases if c.case_id not in done}
        for future in as_completed(futures):
            out = future.result()
            f.write(json.dumps(out, ensure_ascii=False, default=str)+"\n"); f.flush()
            records.append(out)
            if len(records) % 12 == 0:
                print(json.dumps({"split":split,"completed_new":len(records),"usage":client.usage}),flush=True)
    write_json(OUT / f"review_usage_v2_{split}.json", client.usage)
    print(json.dumps({"split":split,"count":len(read_jsonl(p)),"usage":client.usage}),flush=True)


def run_retrieval():
    cases = [c for c in load_cases(BENCH, split="test") if c.gold.decision in ("MODIFY","REJECT") and c.gold.articles]
    predictions = {}
    for lang, group in [("en","main"),("zh","language")]:
        predictions[lang] = {r["case_id"]:r for r in read_jsonl(ROOT/f"results/raw/{group}/glm-5.3-flash/cgllm__{lang}__T0.jsonl") if r["repeat"]==0}
    rows=[]; inventory=[]
    for lang in ("en","zh"):
        for retr in (HybridRetriever(lang=lang,mode="bm25"),BilingualBM25(lang)):
            inventory.append({"lang":lang,"retriever":retr.describe(),"articles":len(retr.articles),"parallel_matches":getattr(retr,"parallel_matches",None)})
            for c in cases:
                qs=queries(c,lang)
                pred=predictions[lang][c.case_id]
                parts=[]
                for t in pred["engine"].get("triggers",[]):
                    rule=default_table().by_id(t["constraint_id"])
                    parts.append(f"{rule.name}. {rule.quote_en if lang=='en' else rule.quote_zh} {rule.exemption}")
                qs["predicted_constraint_quote"]=" ".join(parts) or "flight activity application approval controlled airspace"
                for qt,q in qs.items():
                    ids=[h.article_id for h in retr.retrieve(q,k=10)]
                    rows.append(dict(lang=lang,retriever=retr.describe(),query=qt,case_id=c.case_id,recipe=c.recipe,
                                     query_uses_reference_triggers=qt in ("constraint_name","constraint_quote"),**score(ids,set(c.gold.articles))))
    df=pd.DataFrame(rows); df.to_csv(OUT/"retrieval_per_case.csv",index=False)
    df.groupby(["lang","retriever","query"]).agg(n=("case_id","size"),recall_at_5=("recall@5","mean"),mrr=("mrr","mean")).reset_index().to_csv(OUT/"retrieval_summary.csv",index=False)
    write_json(OUT/"retrieval_inventory.json",inventory)


def run_audit():
    cases={c.case_id:c for c in load_cases(BENCH)}
    for p in (ROOT/"data/benchmark/v1").glob("*.jsonl"):
        if p.name!="cases.jsonl":
            try: cases.update({c.case_id:c for c in load_cases(p)})
            except Exception: pass
    summary=[]; examples=[]; citations=[]
    for group in ("main","language","robustness","ablation","temperature"):
        for p in (ROOT/f"results/raw/{group}/glm-5.3-flash").glob("cgllm__*.jsonl"):
            records=read_jsonl(p)
            for r in records:
                if r["decision"]=="ESCALATE" and r["gold_decision"]!="ESCALATE":
                    rev=r.get("review") or {}
                    examples.append(dict(group=group,case_id=r["case_id"],recipe=r["recipe"],repeat=r["repeat"],gold=r["gold_decision"],
                                         engine=r.get("pre_escalation_decision"),review=rev.get("decision"),corrections=rev.get("corrections"),
                                         reasons=rev.get("escalation_reasons"),explanation=rev.get("explanation")))
            summary.append(dict(group=group,file=p.name,n=len(records),accuracy=accuracy(records),upr=unsafe_permissive_rate(records),**escalation_stats(records)))
            if group in ("main","language"):
                corpus_ids={a.article_id for a in load_corpus(REG_DIR,records[0]["lang"])}
                for variant in ("original_union","provided_evidence_only","decision_sources_only"):
                    transformed=[]
                    for r in records:
                        row=copy.deepcopy(r)
                        mapped=row.get("engine",{}).get("articles",[])
                        if variant=="provided_evidence_only":
                            allowed=[]
                            for a in mapped+row.get("retrieved",[]):
                                if a not in allowed and a in corpus_ids: allowed.append(a)
                            allowed=allowed[:max(5,len(mapped))]
                            row["cited_articles"]=[a for a in row.get("cited_articles",[]) if a in allowed]
                        elif variant=="decision_sources_only": row["cited_articles"]=mapped
                        transformed.append(row)
                    citations.append(dict(group=group,variant=variant,**citation_stats(transformed,cases,corpus_ids)))
    pd.DataFrame(summary).to_csv(OUT/"review_original_summary.csv",index=False)
    write_jsonl(OUT/"review_escalation_examples.jsonl",examples)
    pd.DataFrame(citations).to_csv(OUT/"citation_replay_summary.csv",index=False)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("action",choices=["audit","retrieval","review"]); ap.add_argument("--split",default="dev"); ap.add_argument("--limit",type=int); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="audit": run_audit()
    elif args.action=="retrieval": run_retrieval()
    else: run_review(args.split,args.limit)


if __name__=="__main__": main()
