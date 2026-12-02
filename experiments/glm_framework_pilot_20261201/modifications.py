"""Offline verification of geometric proposals on the 156-case English development pilot."""
import json
from datetime import datetime
from math import isfinite

from experiments.common import ROOT
from src.benchmark.schema import load_cases
from src.pipelines.baselines import parse_decision_output
from src.policy.engine import RuleEngine
from src.policy.modification import verify_modification

OUT = ROOT / "results/glm_framework_pilot_20261201"
DATA = ROOT / "data/benchmark/v1_2/cases.jsonl"
METHODS = ("prompt_rules_rag", "extracted_engine", "reviewed_engine")
FIELDS = ("time_start", "time_end", "altitude_min_m", "altitude_max_m")


def check(case, decision, proposal, engine):
    fields = [field for field in FIELDS if isinstance(proposal, dict) and proposal.get(field) not in ("", None)]
    row = {"decision": decision, "returned": decision == "MODIFY" and bool(fields),
           "four_fields": len(fields) == 4 and decision == "MODIFY", "rule_valid": False,
           "duration_preserved": False, "duration_change_minutes": None, "executable": False}
    if not row["returned"]:
        row["reason"] = "Decision does not release an alternative" if decision != "MODIFY" else "No concrete parameter supplied"
        return row

    facts = case.gold.request_facts()
    try:
        report = verify_modification(engine, facts, case.context, proposal)
        row["rule_valid"] = bool(report["valid"])
        row["remaining_conditions"] = report.get("conditions", [])
        row["changed"] = bool(report.get("changed"))
        row["reason"] = report.get("reason", "")
        start = datetime.fromisoformat(str(proposal.get("time_start") or facts.time_start))
        end = datetime.fromisoformat(str(proposal.get("time_end") or facts.time_end))
        delta = (end - start) - (facts.time_end - facts.time_start)
        row["duration_change_minutes"] = delta.total_seconds() / 60
        row["duration_preserved"] = delta.total_seconds() == 0
        lo, hi = [float(proposal[field]) if field in fields else getattr(facts, field)
                  for field in FIELDS[2:]]
        lo = 0 if lo is None else lo
        bounds_valid = isfinite(lo) and isfinite(hi) and 0 <= lo < hi and start < end
        row["executable"] = (row["rule_valid"] and row["changed"] and row["four_fields"]
                             and row["duration_preserved"] and bounds_valid)
    except (TypeError, ValueError, OverflowError) as exc:
        row["reason"] = str(exc)
    return row


def score(records, cases):
    expected = {case.case_id for case in cases}
    ids = [record["case_id"] for record in records]
    if set(ids) != expected or len(ids) != len(expected):
        raise ValueError(f"Expected exactly {len(expected)} unique development results, found {len(ids)} rows and {len(set(ids))} IDs.")
    index = {record["case_id"]: record for record in records}
    engine = RuleEngine()
    details = []
    for case in cases:
        if case.gold.modification is None:
            continue
        if case.gold.decision != "MODIFY":
            raise ValueError(f"Inconsistent reference proposal for {case.case_id}")
        record = index[case.case_id]
        llm_plan = parse_decision_output(record["calls"]["baseline"]["raw_text"]).get("modification")
        engine_plan = record["engine_and_review"]["engine"]["modification"]
        for method in METHODS:
            proposal = llm_plan if method == "prompt_rules_rag" else engine_plan
            details.append({"case_id": case.case_id, "method": method,
                            **check(case, record["decisions"][method], proposal, engine)})
    summary = {}
    for method in METHODS:
        method_rows = [row for row in details if row["method"] == method]
        counts = {key: sum(row[key] for row in method_rows)
                  for key in ("returned", "four_fields", "rule_valid", "duration_preserved", "executable")}
        counts["eligible"] = len(method_rows)
        counts["predicted_modify"] = sum(row["decision"] == "MODIFY" for row in method_rows)
        summary[method] = counts
    return summary, details


def main():
    cases = load_cases(DATA, split="dev")
    records = [json.loads(line) for line in (OUT / "cases.jsonl").read_text().splitlines() if line.strip()]
    summary, details = score(records, cases)
    protocol = {
        "subset": "v1.2 开发集，参考方案要求时间或高度调整的全部申请",
        "returned": "最终判为 MODIFY 且返回含至少一个时段或高度字段的方案。",
        "rule_valid": "参照既有实验，使用参考事实与原上下文回代完整规则引擎。未给字段沿用原申请，文书或设备条件可以保留。",
        "executable": "方案须通过规则检查、明确给出开始和结束时间以及高度上下界、实际改变计划、保持原时长，并满足非负且非空的高度区间。",
        "validation": "这里检验研究规则和运行参数的一致性。三种方法使用同一组参考事实。",
    }
    (OUT / "geometric_modifications.json").write_text(
        json.dumps({"protocol": protocol, "methods": summary, "cases": details}, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
