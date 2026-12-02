"""Pool scheduler counts and compare feasible alternatives at identical traffic snapshots."""
import argparse
import json
from pathlib import Path

import pandas as pd


COUNTS = [
    "requests", "arranged_n", "proposed_arranged_n", "modified_n",
    "repair_eligible_n", "successful_repair_n", "independent_invalid_proposal_n",
    "task_invalid_proposal_n",
]


def pool(directory):
    batches = pd.read_csv(directory / "batch_results.csv")
    batches.groupby("mode")[COUNTS].sum().to_csv(directory / "totals.csv")


def paired_costs(directory):
    comparisons = []
    for path in sorted((directory / "raw").glob("*.jsonl")):
        with path.open() as stream:
            records = pd.DataFrame.from_records(json.loads(line) for line in stream if line.strip())
        for case_id, group in records.groupby("case_id"):
            if group.snapshot_sha256.nunique() != 1 or group["mode"].duplicated().any():
                raise ValueError(f"Inconsistent fixed-snapshot records for {case_id}")
            arms = {row["mode"]: row for row in group.to_dict("records")}
            joint = arms["joint"]
            for name in ("altitude_only", "time_only"):
                other = arms[name]
                if not all(row["arranged"] and row["modification"] for row in (joint, other)):
                    continue
                cx, cy = joint["modification"]["cost"], other["modification"]["cost"]
                if cx > cy + 1e-9:
                    raise ValueError(f"Joint search exceeded its single-axis comparator for {case_id}")
                comparisons.append(dict(case_id=case_id, comparator=name, joint_cost=cx,
                                        other_cost=cy, reduction=cy-cx, tie=abs(cy-cx) < 1e-9))
    columns = ["case_id", "comparator", "joint_cost", "other_cost", "reduction", "tie"]
    rows = pd.DataFrame.from_records(comparisons, columns=columns).sort_values(["case_id", "comparator"])
    rows.to_csv(directory / "paired_cost_rows.csv", index=False)
    rows.groupby("comparator").agg(n=("case_id", "size"), joint_mean=("joint_cost", "mean"),
                                  other_mean=("other_cost", "mean"), ties=("tie", "sum"),
                                  mean_reduction=("reduction", "mean")).to_csv(directory / "paired_cost.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stateful", type=Path)
    parser.add_argument("fixed", type=Path)
    args = parser.parse_args()
    pool(args.stateful)
    pool(args.fixed)
    paired_costs(args.fixed)
