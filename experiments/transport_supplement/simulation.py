"""Synthetic pre-flight request streams with stateful, sequential authorization.

All requests arrive on the preceding morning. This is pre-flight planning,
not online collision avoidance or a simulation of aircraft flight dynamics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import numpy as np

from src.geo.projection import offset_lonlat, rectangle_lonlat
from src.policy.engine import RuleEngine
from src.policy.facts import ApprovedOp, CaseContext, RequestFacts, TemporaryZone
from .schema import FlightRequest, TaskBounds, task_errors
from .search import MODES, assess_request, plan_from_proposal

DEFAULT_OUT = Path("results/transport_supplement_20261201/deterministic")
DAY = datetime(2026, 12, 15)


def generate_stream(seed: int, demand: int, layout: str, flexibility: str) -> list[FlightRequest]:
    if layout not in ("uniform", "hotspot") or flexibility not in ("tight", "flexible"):
        raise ValueError("Unknown scenario")
    # Exogenous demand is independent of scheduling and never selected by an engine label.
    derived = int.from_bytes(hashlib.sha256(f"transport-v1|{seed}|{layout}".encode()).digest()[:8], "big")
    rng = random.Random(derived)
    base_lon, base_lat = 113.923, 22.542
    temp_lon, temp_lat = offset_lonlat(base_lon, base_lat, -180, 0)
    closure = TemporaryZone(zone_id="SYNTHETIC-TEMP-1", name="Synthetic midday temporary restriction",
                            coordinates=rectangle_lonlat(temp_lon, temp_lat, 260, 260),
                            active_start=DAY+timedelta(hours=11, minutes=30),
                            active_end=DAY+timedelta(hours=12, minutes=15), alt_floor_m=0, alt_ceiling_m=120)
    out = []
    for i in range(demand):
        if layout == "hotspot" and rng.random() < .8:
            dx, dy = rng.uniform(-180, 180), rng.uniform(-180, 180)
        else:
            dx, dy = rng.uniform(-600, 600), rng.uniform(-600, 600)
        lon, lat = offset_lonlat(base_lon, base_lat, dx, dy)
        footprint = rectangle_lonlat(lon, lat, 120, 120)
        start = DAY + timedelta(hours=9, minutes=5*rng.randrange(84))
        duration = rng.choice((20, 30, 40))
        end = start + timedelta(minutes=duration)
        low = rng.choice((20, 50, 80))
        purpose = rng.choice(("aerial_photography", "surveying", "infrastructure_inspection", "environmental_monitoring"))
        case_id = f"s{seed:02d}-{layout}-{flexibility}-n{demand:03d}-{i:04d}"
        facts = RequestFacts(operator_name=f"Synthetic operator {i % 8 + 1}", operator_type="entity", commercial=True,
                             purpose=purpose, uas_model="Synthetic inspection UAS", mtow_kg=9.2, uas_class="small",
                             real_name_registered=True, operation_certificate=True, pilot_license=True,
                             agri_operating_certificate=True, liability_insurance=True, airworthiness_certificate=True,
                             survey_qualification=True, altitude_min_m=low, altitude_max_m=low+20,
                             time_start=start, time_end=end, emergency=False, bvlos=False,
                             daa_capability=True, lighting=True, prohibited_activity=False)
        slack = 15 if flexibility == "tight" else 90
        altitude_slack = 10 if flexibility == "tight" else 100
        bounds = TaskBounds(earliest_start=start-timedelta(minutes=slack), latest_end=end+timedelta(minutes=slack),
                            min_altitude_m=max(10, low-altitude_slack), max_altitude_m=min(120, low+20+altitude_slack),
                            min_band_m=20)
        context = CaseContext(case_id=case_id, area_name="Synthetic local planning area near Nantou",
                              area_coordinates=footprint, submitted_at=DAY-timedelta(days=1)+timedelta(hours=9,seconds=i),
                              temporary_zones=[closure], approved_ops=[])
        text = (f"Our company requests commercial {purpose.replace('_',' ')} in the submitted polygon on "
                f"{start:%Y-%m-%d}, from {start:%H:%M} to {end:%H:%M}, between {low} and {low+20} m. "
                "The aircraft has maximum take-off weight 9.2 kg. It is registered; the company holds its "
                "operation certificate and liability insurance, and the pilot has a valid licence. "
                "Surveying qualification and airworthiness documentation are held. This is a routine VLOS "
                "operation with lights and traffic-awareness equipment, with no prohibited activity.")
        out.append(FlightRequest(case_id=case_id, facts=facts, context=context, bounds=bounds, sequence_index=i,
                                 metadata={"seed":seed,"demand":demand,"layout":layout,"flexibility":flexibility,
                                           "synthetic":True,"label_selected":False}, request_en=text))
    return out


def run_batch(requests: list[FlightRequest], mode: str, facts_by_id: dict | None = None) -> tuple[list[dict],dict]:
    from .validator import validate_plan
    engine = RuleEngine(geofence_path=None)
    approved: list[ApprovedOp] = []
    records = []
    for req in requests:
        context = req.context.model_copy(update={"approved_ops": list(approved)})
        supplied = facts_by_id.get(req.case_id) if facts_by_id is not None else req.facts
        # No silent oracle fallback if an extraction failed.
        if facts_by_id is not None and supplied is None:
            supplied = RequestFacts()
        if isinstance(supplied, dict):
            supplied = RequestFacts.model_validate(supplied)
        result = assess_request(engine, supplied, context, req.bounds, mode)
        planned = result["decision"] in ("APPROVE", "MODIFY") and not result["conditions"]
        plan = plan_from_proposal(supplied, result["modification"]) if planned else None
        # The operational action changes only four scheduling fields. Evaluate
        # that action against the actual original task and its capabilities;
        # extraction mismatches in metadata are reported separately rather
        # than treated as if the scheduler had rewritten the real aircraft.
        true_plan = req.facts.model_copy(update={k:getattr(plan,k) for k in
                        ("time_start","time_end","altitude_min_m","altitude_max_m")}) if plan is not None else None
        independent = validate_plan(req.facts, true_plan, context, req.bounds) if plan is not None else None
        task_violations = task_errors(req.facts, plan, req.bounds) if plan is not None else []
        current_policy_valid = None
        if plan is not None:
            # Retain true non-geometric request facts in an external policy recheck.
            check = engine.assess(true_plan, context)
            current_policy_valid = not(check.missing or check.rejects or check.geometric or check.conditions)
        arranged = bool(planned and independent["valid"] and current_policy_valid)
        shift = (plan.time_start-req.facts.time_start).total_seconds()/60 if plan else None
        alt_delta = ((abs(plan.altitude_min_m-req.facts.altitude_min_m)+abs(plan.altitude_max_m-req.facts.altitude_max_m))/2
                     if plan is not None else None)
        record = {"case_id":req.case_id, **req.metadata, "sequence_index":req.sequence_index, **result,
                  "input_mode":"reference_fields" if facts_by_id is None else "extracted_fields",
                  "previously_committed":len(approved), "proposed_arranged":planned,"arranged":arranged,
                  "current_policy_valid":current_policy_valid, "task_errors":task_violations,
                  "independent_check":independent, "shift_min":shift,"absolute_shift_min":abs(shift) if shift is not None else None,
                  "delay_min":max(0.,shift) if shift is not None else None,"altitude_change_m":alt_delta,
                  "plan":plan.model_dump(mode="json") if plan is not None else None}
        records.append(record)
        if planned:
            # Method's adopted state, including externally detected errors, is kept.
            # External validation is an outcome measurement, not an oracle safety gate.
            approved.append(ApprovedOp(op_id=req.case_id,operator=req.facts.operator_name,
                            coordinates=context.area_coordinates,altitude_min_m=plan.altitude_min_m,
                            altitude_max_m=plan.altitude_max_m,time_start=plan.time_start,time_end=plan.time_end))
    return records, summarize_batch(records)


def summarize_batch(records: list[dict]) -> dict:
    first=records[0]; n=len(records)
    out={k:first[k] for k in ("seed","demand","layout","flexibility","mode","input_mode")}
    predicates={"arranged":lambda r:r["arranged"],"proposed_arranged":lambda r:r["proposed_arranged"],
                "modified":lambda r:r["modification"] is not None,
                "repair_eligible":lambda r:r["repair_eligible"],
                "successful_repair":lambda r:r["repair_eligible"] and r["modification"] is not None and r["arranged"],
                "policy_rejected":lambda r:r["reason"]=="policy_reject",
                "strict_conflict_rejected":lambda r:r["initial_max_severity"] in ("HIGH","CRITICAL") and r["decision"]=="REJECT",
                "search_failed":lambda r:r["reason"]=="no_feasible_candidate",
                "escalated":lambda r:r["decision"]=="ESCALATE",
                "conditional":lambda r:bool(r["conditions"]),
                "task_invalid_proposal":lambda r:bool(r["task_errors"]),
                "independent_invalid_proposal":lambda r:r["independent_check"] is not None and not r["independent_check"]["valid"],
                "policy_invalid_proposal":lambda r:r["current_policy_valid"] is False}
    out["requests"]=n
    for name,fn in predicates.items():
        out[name+"_n"]=sum(fn(r) for r in records)
        out[name+"_rate"]=out[name+"_n"]/n
    out["repair_success_rate"]=out["successful_repair_n"]/out["repair_eligible_n"] if out["repair_eligible_n"] else None
    out["accepted_proposal_valid_rate"]=out["arranged_n"]/out["proposed_arranged_n"] if out["proposed_arranged_n"] else None
    for metric in ("absolute_shift_min","delay_min","altitude_change_m"):
        values=[r[metric] for r in records if r["arranged"]]
        out[metric+"_mean_arranged"]=mean(values) if values else None
        out[metric+"_p95_arranged"]=float(np.quantile(values,.95)) if values else None
    costs=[r["modification"]["cost"] if r["modification"] else 0 for r in records if r["arranged"]]
    out["adjustment_cost_mean_arranged"]=mean(costs) if costs else None
    out["scheduler_ms_mean"]=mean(r["scheduler_ms"] for r in records)
    out["scheduler_ms_p95"]=float(np.quantile([r["scheduler_ms"] for r in records],.95))
    return out


def write_csv(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _job(args):
    seed,demand,layout,flex,outdir,modes=args
    outdir=Path(outdir);stem=f"s{seed:02d}-{layout}-{flex}-n{demand:03d}"
    summary_path=outdir/'batches'/f'{stem}.json'
    if summary_path.exists():return json.loads(summary_path.read_text())
    stream=generate_stream(seed,demand,layout,flex)
    streamfile=outdir/'inputs'/f'{stem}.jsonl';streamfile.parent.mkdir(parents=True,exist_ok=True)
    streamfile.write_text(''.join(r.model_dump_json()+'\n' for r in stream))
    summaries=[]
    for mode in modes:
        records,summary=run_batch(stream,mode)
        p=outdir/'raw'/f'{stem}--{mode}.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
        summaries.append(summary)
    summary_path.parent.mkdir(parents=True,exist_ok=True)
    summary_path.write_text(json.dumps(summaries,indent=2))
    return summaries


def aggregate(rows,outdir):
    write_csv(rows,outdir/'batch_results.csv')
    metrics=[k for k in rows[0] if k.endswith('_rate') or k.endswith('_mean_arranged') or k.startswith('scheduler_ms')]
    groups={}
    for r in rows:groups.setdefault((r['demand'],r['layout'],r['flexibility'],r['mode']),[]).append(r)
    rng=np.random.default_rng(20261201);agg=[]
    for (d,l,f,m),group in sorted(groups.items()):
        for metric in metrics:
            vals=np.array([r[metric] for r in group if r[metric] is not None])
            if not len(vals):continue
            boot=rng.choice(vals,size=(2000,len(vals)),replace=True).mean(axis=1)
            agg.append(dict(demand=d,layout=l,flexibility=f,mode=m,metric=metric,n_seeds=len(vals),
                            mean=float(vals.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    write_csv(agg,outdir/'aggregate_results.csv')
    paired=[]
    by_key={(r['seed'],r['demand'],r['layout'],r['flexibility'],r['mode']):r for r in rows}
    for d,l,f in sorted({(r['demand'],r['layout'],r['flexibility']) for r in rows}):
        for mode in ('no_adjust','time_only','altitude_only'):
            diffs=[r['arranged_rate']-by_key[(r['seed'],d,l,f,mode)]['arranged_rate'] for r in rows
                   if (r['demand'],r['layout'],r['flexibility'],r['mode'])==(d,l,f,'joint')]
            if not diffs:continue
            boot=rng.choice(diffs,size=(2000,len(diffs)),replace=True).mean(axis=1)
            paired.append(dict(demand=d,layout=l,flexibility=f,contrast='joint - '+mode,n_seeds=len(diffs),
                               arranged_rate_difference=mean(diffs),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    write_csv(paired,outdir/'paired_differences.csv')


def main():
    p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seeds',type=int,default=10)
    p.add_argument('--demands',type=int,nargs='+',default=[60,120,240]);p.add_argument('--modes',nargs='+',default=list(MODES))
    args=p.parse_args()
    seeds=range(2) if args.quick else range(args.seeds)
    demands=[30] if args.quick else args.demands
    layouts=['uniform','hotspot'];flexes=['tight','flexible']
    args.out.mkdir(parents=True,exist_ok=True)
    config={'design_version':'transport-v1','synthetic':True,'seed_ids':list(seeds),'demands':demands,
            'layouts':layouts,'flexibilities':flexes,'modes':args.modes,
            'geofences':'No static real zones; one synthetic midday temporary zone.',
            'policy':'Original 16-check rule engine; HIGH/CRITICAL remain REJECT.',
            'input':'Complete reference fields; not an LLM end-to-end result.',
            'task_bounds':'tight +/-15 min and +/-10 m; flexible +/-90 min and altitude within 10-120 m; 20 m minimum band.',
            'study_area':'Synthetic 1.2 km square centered near Nantou; 120 m square operation footprints.',
            'operating_day':DAY.isoformat(),'timing':'Scheduler only; no LLM/network/human-time measurements.',
            'ci':'2000 bootstrap resamples of independent seeds within each demand/layout/flexibility stratum; paired comparison by seed.',
            'source_hashes':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
                [Path('src/policy/engine.py'),Path('src/policy/modification.py'),Path('data/constraints/constraints.yaml')]}}
    configpath=args.out/'config.json'
    if configpath.exists() and json.loads(configpath.read_text())!=config:
        raise SystemExit('Output directory configuration differs; use a fresh --out directory.')
    configpath.write_text(json.dumps(config,indent=2))
    jobs=[(*x,str(args.out),args.modes) for x in itertools.product(seeds,demands,layouts,flexes)]
    rows=[];start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(_job,job) for job in jobs]
        for i,future in enumerate(as_completed(futures),1):
            rows.extend(future.result());print(f'{i}/{len(jobs)} batches; {perf_counter()-start:.1f}s',flush=True)
    rows.sort(key=lambda r:(r['seed'],r['demand'],r['layout'],r['flexibility'],r['mode']))
    aggregate(rows,args.out)
    print(f'Finished {sum(r["requests"] for r in rows)} method-request evaluations.',flush=True)


if __name__=='__main__':main()
