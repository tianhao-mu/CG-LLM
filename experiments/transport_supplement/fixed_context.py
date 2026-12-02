"""Paired local repair comparisons on identical, exogenous planning snapshots.

The background is updated only by the no-adjust reference-field policy.
Alternative methods never change another method's snapshot. This complements
the separate stateful experiment, and is not a new independent dataset.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import hashlib

from src.policy.engine import RuleEngine
from src.policy.facts import ApprovedOp
from .simulation import generate_stream, summarize_batch, aggregate
from .search import MODES, assess_request, plan_from_proposal, bounded_search
from .schema import task_errors
from .validator import validate_plan


def job(args):
    seed, layout, flexibility, demand, outdir = args
    outdir = Path(outdir)
    stem = f's{seed}-{layout}-{flexibility}-n{demand}'
    path = outdir / 'raw' / (stem + '.jsonl')
    if path.exists():
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        return [summarize_batch([r for r in rows if r['mode'] == m]) for m in MODES]
    engine = RuleEngine(geofence_path=None)
    approved = []
    rows = []
    optimality_checks = 0
    for req in generate_stream(seed, demand, layout, flexibility):
        ctx = req.context.model_copy(update={'approved_ops': list(approved)})
        original = req.facts
        snapshot_digest = hashlib.sha256(ctx.model_dump_json().encode()).hexdigest()
        for mode in MODES:
            result = assess_request(engine, original, ctx, req.bounds, mode)
            proposed = result['decision'] in ('APPROVE', 'MODIFY') and not result['conditions']
            plan = plan_from_proposal(original, result['modification']) if proposed else None
            independent = validate_plan(original, plan, ctx, req.bounds) if plan else None
            check = engine.assess(plan, ctx) if plan else None
            policy_valid = not(check.missing or check.rejects or check.geometric or check.conditions) if check else None
            shift = (plan.time_start-original.time_start).total_seconds()/60 if plan else None
            row = dict(case_id=req.case_id, **req.metadata, sequence_index=req.sequence_index, **result,
                       input_mode='reference_fields', snapshot_sha256=snapshot_digest,
                       previously_committed=len(approved), proposed_arranged=proposed,
                       arranged=bool(proposed and independent['valid'] and policy_valid),
                       current_policy_valid=policy_valid,
                       task_errors=task_errors(original, plan, req.bounds) if plan else [],
                       independent_check=independent,
                       shift_min=shift, absolute_shift_min=abs(shift) if shift is not None else None,
                       delay_min=max(0., shift) if shift is not None else None,
                       altitude_change_m=(abs(plan.altitude_min_m-original.altitude_min_m)+abs(plan.altitude_max_m-original.altitude_max_m))/2 if plan else None,
                       plan=plan.model_dump(mode='json') if plan else None)
            if mode == 'joint' and result['repair_eligible'] and optimality_checks < 3:
                exact, stats = bounded_search(engine, original, ctx, req.bounds, mode, exhaustive=True)
                returned = result['modification']
                agreement = (exact is None and returned is None) or (exact is not None and returned is not None and abs(exact['cost']-returned['cost']) < 1e-8)
                assert agreement, (req.case_id, exact, returned)
                row['exhaustive_cost_check'] = agreement
                row['exhaustive_candidates_examined'] = stats['candidates_examined']
                optimality_checks += 1
            rows.append(row)
        # Only the no-adjust outcome creates the shared next snapshot.
        base = rows[-len(MODES)]
        if base['proposed_arranged']:
            approved.append(ApprovedOp(op_id=req.case_id, operator=original.operator_name,
                                       coordinates=ctx.area_coordinates, altitude_min_m=original.altitude_min_m,
                                       altitude_max_m=original.altitude_max_m,
                                       time_start=original.time_start, time_end=original.time_end))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    return [summarize_batch([r for r in rows if r['mode'] == m]) for m in MODES]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('results/transport_supplement_20261201/fixed_context'))
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--demand', type=int, default=120)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = {'version':1, 'source':'same transport-v1 synthetic generator; not a separate independent validation dataset',
              'seed_ids':list(range(args.seeds)), 'demand':args.demand,
              'background_update':'no_adjust reference-field outcomes only',
              'modes':list(MODES), 'optimality_check':'first 3 repair-eligible cases per stream; full discrete enumeration'}
    config_path = args.out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit('Output configuration differs; use a new directory.')
    config_path.write_text(json.dumps(config, indent=2))
    jobs = [(s,l,f,args.demand,str(args.out)) for s in range(args.seeds)
            for l in ('uniform','hotspot') for f in ('tight','flexible')]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(job,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            rows.extend(f.result());print(f'{i}/{len(jobs)} paired snapshot streams',flush=True)
    rows.sort(key=lambda r:(r['seed'],r['layout'],r['flexibility'],r['mode']))
    aggregate(rows,args.out)


if __name__=='__main__': main()
