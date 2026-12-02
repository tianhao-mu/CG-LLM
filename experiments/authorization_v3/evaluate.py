"""Paired, offline evaluation. Inputs and source-code digests are recorded per group."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from time import perf_counter

from scipy.stats import binomtest

from experiments.authorization_v3.ablate import build_engines, plain_engine, predict
from experiments.common import ROOT
from experiments.glm_framework_pilot_20261201.modifications import check as verify_plan
from src.benchmark.schema import load_cases
from src.eval.metrics import (FACT_FIELDS, LABELS, PERMISSIVENESS, _field_equal, decision_cost,
                              macro_f1)

OUT = ROOT / "results/authorization_v3"
DATA = ROOT / "data/benchmark/v1_2"
CODE = [ROOT / p for p in ("experiments/authorization_v3/ablate.py", "experiments/authorization_v3/evaluate.py",
                           "src/pipelines/grounded_authorization.py", "src/policy/engine.py",
                           "src/policy/modification.py","src/pipelines/regex_extract.py","src/eval/metrics.py",
                           "experiments/glm_framework_pilot_20261201/modifications.py")]


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_index(rows, expected=None):
    indexed = {r["case_id"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate case IDs")
    if expected is not None and set(indexed) != set(expected):
        raise ValueError(f"Unpaired IDs: {len(set(expected)-set(indexed))} missing, {len(set(indexed)-set(expected))} extra")
    return indexed


def ratio(n, d):
    return n / d if d else None


def wilson(k, n):
    if not n:
        return None, None
    ci = binomtest(k, n).proportion_ci(confidence_level=.95, method="wilson")
    return float(ci.low), float(ci.high)


def scored(method, prediction, case, reference_engine, extraction=None):
    # All reference fields are read in this scoring stage alone.
    label = prediction.get("decision") or "INVALID"
    ref = case.gold
    proposal = prediction.get("modification")
    engine_record = prediction.get("engine") or {}
    trace = prediction.get("grounding_trace") or {}
    facts = prediction.get("facts")
    triggers = sorted(set(prediction.get("violated_constraints", engine_record.get("trigger_ids", [])) or []))
    articles = sorted(set(prediction.get("cited_articles", engine_record.get("articles", [])) or []))
    corrections = []
    if facts and extraction:
        for field in FACT_FIELDS:
            if facts.get(field) != extraction.get(field):
                corrections.append(field)
    mismatches = ([field for field in FACT_FIELDS if not _field_equal(field, facts.get(field), ref.facts.get(field))]
                  if facts is not None else None)
    return {
        "case_id":case.case_id, "parent_id": case.parent_id, "recipe":case.recipe, "method":method,
        "reference":ref.decision, "decision":label, "reference_triggers":sorted(set(ref.trigger_ids)),
        "returned_triggers":triggers, "reference_articles":sorted(set(ref.articles)), "returned_articles":articles,
        "trigger_exact":set(triggers)==set(ref.trigger_ids), "citation_exact":set(articles)==set(ref.articles),
        "citation_match":len(set(articles) & set(ref.articles)), "triggers_match":len(set(triggers)&set(ref.trigger_ids)),
        "eligible_for_modification":ref.modification is not None,
        "proposal":proposal, "proposal_check":verify_plan(case, label, proposal, reference_engine),
        "fact_corrections":corrections, "field_mismatches":mismatches, "escalation_reason":trace.get("reason"),
        "grounding_trace": trace if corrections or trace.get("reason") else None,
        "correct":label==ref.decision, "overly_permissive":label in PERMISSIVENESS and ref.decision in ("REJECT","MODIFY") and PERMISSIVENESS[label]>PERMISSIVENESS[ref.decision],
    }


def summarize(rows):
    n = len(rows)
    dec = [r for r in rows if r["reference"] in LABELS]
    risk = [r for r in rows if r["reference"] in ("MODIFY","REJECT")]
    geometry = [r for r in rows if r["eligible_for_modification"]]
    covered = [r for r in dec if r["decision"] in LABELS]
    all_props = [r for r in rows if r["proposal_check"]["returned"]]
    supported = sum(r["citation_match"] for r in dec)
    n_cited = sum(len(r["returned_articles"]) for r in dec)
    n_reference_cites = sum(len(r["reference_articles"]) for r in dec)
    required = sum(len(r["reference_triggers"]) for r in dec)
    triggers_returned = sum(len(r["returned_triggers"]) for r in dec)
    matched_triggers = sum(r["triggers_match"] for r in dec)
    frows = [r for r in rows if r["field_mismatches"] is not None]
    correct = sum(r["correct"] for r in rows)
    unsafe = sum(r["overly_permissive"] for r in risk)
    returned = sum(r["proposal_check"]["returned"] for r in geometry)
    executable = sum(r["proposal_check"]["executable"] for r in geometry)
    ai = wilson(correct,n)
    ui = wilson(unsafe,len(risk))
    return dict(
        method=rows[0]["method"], n=n, correct=correct, accuracy=correct/n, accuracy_ci_low=ai[0], accuracy_ci_high=ai[1],
        macro_f1_three_decisive=macro_f1([{"gold_decision":r["reference"],"decision":r["decision"]} for r in rows]),
        overly_permissive=unsafe, risk_n=len(risk), upr=ratio(unsafe,len(risk)), upr_ci_low=ui[0], upr_ci_high=ui[1],
        covered=len(covered), decisive_n=len(dec), coverage=ratio(len(covered),len(dec)),
        selective_accuracy=ratio(sum(r["correct"] for r in covered),len(covered)), incomplete_n=n-len(dec),
        correct_referral_incomplete=sum(r["decision"]==r["reference"]=="ESCALATE" for r in rows),
        abstain_decisive=sum(r["decision"]=="ESCALATE" for r in dec), invalid=sum(r["decision"]=="INVALID" for r in rows),
        cost_per_request=sum(decision_cost(r["reference"],r["decision"]) for r in rows)/n,
        geometric_n=len(geometry), proposals_returned=returned, executable_proposals=executable,
        rule_valid_proposals=sum(r["proposal_check"]["rule_valid"] for r in geometry),
        executable_yield=ratio(executable,len(geometry)), executable_given_return=ratio(executable,returned),
        all_proposals_n=len(all_props), invalid_all_proposals=sum(not r["proposal_check"]["executable"] for r in all_props),
        citation_match=supported, cited_item_n=n_cited, reference_item_n=n_reference_cites,
        citation_precision_micro=ratio(supported,n_cited), citation_recall_micro=ratio(supported,n_reference_cites),
        citation_exact=ratio(sum(r["citation_exact"] for r in dec),len(dec)),
        trigger_exact=ratio(sum(r["trigger_exact"] for r in dec),len(dec)),
        trigger_precision_micro=ratio(matched_triggers,triggers_returned), trigger_recall_micro=ratio(matched_triggers,required),
        field_reference_n=len(FACT_FIELDS)*len(frows),
        field_accuracy=ratio(sum(len(FACT_FIELDS)-len(r["field_mismatches"]) for r in frows),len(FACT_FIELDS)*len(frows)),
        field_exact=ratio(sum(not r["field_mismatches"] for r in frows),len(frows)),
        grounding_edited_cases=sum(bool(r["fact_corrections"]) for r in rows),
    )


def comparisons(groups):
    full = unique_index(groups["grounded"])
    result = []
    for method, other in groups.items():
        if method == "grounded":
            continue
        indexed = unique_index(other,full)
        c = Counter((r["correct"], indexed[k]["correct"]) for k,r in full.items())
        wins, losses = c[True,False], c[False,True]
        flip = [k for k,r in full.items() if r["decision"]!=indexed[k]["decision"]]
        result.append(dict(full="grounded", other=method, n=len(full), both_correct=c[True,True], both_wrong=c[False,False],
                           full_only_correct=wins, other_only_correct=losses, net_correct=wins-losses,
                           different_decisions=len(flip), accuracy_difference_pp=100*(wins-losses)/len(full),
                           paired_exact_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.0))
    return result


def write_scores(directory, groups):
    save_csv(directory/"metrics.csv", [summarize(rows) for rows in groups.values()])
    save_csv(directory/"paired.csv", comparisons(groups))
    common_keys=["case_id","parent_id","recipe","method","reference","decision","field_mismatches","escalation_reason"]
    errors=[{k:r[k] for k in common_keys} for rows in groups.values() for r in rows if not r["correct"]]
    save_csv(directory/"errors.csv",errors)
    by_recipe = []
    by_field = []
    for method, rows in groups.items():
        strata = defaultdict(list)
        for row in rows:
            strata[row["recipe"]].append(row)
        for recipe, subset in sorted(strata.items()):
            by_recipe.append(dict(method=method, recipe=recipe, n=len(subset),
                                  correct=sum(r["correct"] for r in subset),
                                  overly_permissive=sum(r["overly_permissive"] for r in subset),
                                  risk_n=sum(r["reference"] in ("REJECT","MODIFY") for r in subset),
                                  referred=sum(r["decision"]=="ESCALATE" for r in subset)))
        extracted = [r for r in rows if r["field_mismatches"] is not None]
        if extracted:
            for field in FACT_FIELDS:
                by_field.append(dict(method=method, field=field, n=len(extracted),
                                     field_errors=sum(field in r["field_mismatches"] for r in extracted),
                                     errors_with_wrong_decision=sum(field in r["field_mismatches"] and not r["correct"]
                                                                    for r in extracted)))
    save_csv(directory/"recipes.csv",by_recipe)
    save_csv(directory/"fact_errors.csv",by_field)


def evaluate(group, source_dir=OUT):
    selected = json.loads((source_dir/"groups.json").read_text())[group]
    lang = group.rsplit("_",1)[1]
    file = source_dir/"extractions"/f"{group}.jsonl"
    inputs = unique_index(records(file), selected)
    if any(r.get("lang")!=lang or r.get("error") for r in inputs.values()):
        raise ValueError(f"Input language or API status mismatch in {group}")
    dataset = ("cases.jsonl" if group in ("dev_en","test_en","test_zh") else
               "paraphrased.jsonl" if group.startswith("paraphrase") else "perturbed.jsonl")
    datafile = DATA/dataset
    cases = {c.case_id:c for c in load_cases(datafile)}
    if group.startswith(("paraphrase","typos","distractors","injection","time12h_feet")):
        parents = {c.case_id:c for c in load_cases(DATA/"cases.jsonl")}
        if any(cases[k].text(lang)==parents[cases[k].parent_id].text(lang) for k in selected):
            raise ValueError(f"Unchanged variant in {group}")
    elif any(cases[k].split != group.rsplit("_",1)[0] for k in selected):
        raise ValueError(f"Unexpected split in {group}")
    basefile = source_dir/"baselines"/f"{group}.jsonl"
    baseline = unique_index(records(basefile)) if basefile.exists() else {}
    baseline_design = source_dir/"baseline_groups.json"
    planned = json.loads(baseline_design.read_text())[group]
    if not set(baseline) <= set(planned) <= set(selected):
        raise ValueError("Baseline contains unselected IDs or its sampling design differs from the shared group")
    paired_ready = bool(planned) and set(baseline) == set(planned)
    outdir = source_dir/"evaluation"/group
    outdir.mkdir(parents=True,exist_ok=True)
    engines=build_engines()
    groups=defaultdict(list)
    started=perf_counter()
    for k in selected:
        case=cases[k]
        source=inputs[k]["facts"]
        for method, pred in predict(case, lang, source, engines):
            groups[method].append(scored(method,pred,case,engines[0],source if not method.startswith("regex") else None))
        gold_facts=case.gold.request_facts()
        oracle=plain_engine(gold_facts,case,engines[0])
        groups["oracle_reference_sanity"].append(scored("oracle_reference_sanity",oracle,case,engines[0]))
    with (outdir/"predictions.jsonl").open("w") as f:
        for rows in groups.values():
            for r in rows:
                f.write(json.dumps(r,ensure_ascii=False,default=str)+"\n")
    write_scores(outdir,groups)
    if paired_ready:
        ids=set(baseline)
        matched={m:[r for r in rows if r["case_id"] in ids] for m,rows in groups.items()}
        matched["prompt_baseline"]=[scored("prompt_baseline",baseline[k],cases[k],engines[0]) for k in selected if k in ids]
        paired_dir=outdir/"baseline_paired"
        paired_dir.mkdir(exist_ok=True)
        write_scores(paired_dir,matched)
        (paired_dir/"case_ids.json").write_text(json.dumps([k for k in selected if k in ids],indent=1))
        (paired_dir/"baseline_predictions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,default=str)+"\n" for r in matched["prompt_baseline"]))
    manifest={"group":group,"n":len(inputs),"recipe_counts":dict(Counter(cases[k].recipe for k in selected)),
              "paired_baseline_available":len(baseline), "paired_baseline_planned":len(planned),
              "paired_baseline_report_complete":paired_ready,
              "input_hashes":{str(p.relative_to(ROOT)):fingerprint(p) for p in [source_dir/"groups.json", baseline_design, file,datafile,*([basefile] if paired_ready else [])]},
              "code_hashes":{str(p.relative_to(ROOT)):fingerprint(p) for p in CODE},
              "runtime_seconds_including_scoring":perf_counter()-started,
              "labels":"Rule-engine labels computed from reference facts; trigger and article exactness measure catalogue agreement on decisive reference cases.",
              "oracle":"Reference facts supplied only to the labelled oracle sanity arm and offline scoring.",
              "precision":"Macro F1 on three decision classes, with decisive-case abstentions as errors. Wilson CIs are descriptive case-level intervals; scenarios/variants share parents.",
              "modification":"Complete, changed, duration-preserving time and altitude plan passes all applicable rules on reference facts and context.",
              "search":"time_only locks original height even if above the ceiling; altitude_only locks the requested time; no_repair routes resolvable or unresolved geometric cases to manual planning (without proof of infeasibility)."}
    (outdir/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return outdir


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups",nargs="+")
    for group in parser.parse_args().groups:
        print(evaluate(group), flush=True)
