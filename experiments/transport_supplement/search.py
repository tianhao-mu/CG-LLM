"""Task-bounded variants of existing search; policy rules are not modified."""
from datetime import timedelta
from time import perf_counter
from src.policy.engine import RuleEngine
from src.policy.facts import CaseContext, RequestFacts
from src.policy.modification import (
    TIME_SHIFTS_MIN, _candidate_bands, apply_modification, modification_cost,
    search_modification,
)
from .schema import TaskBounds, task_errors

MODES = ("no_adjust", "time_only", "altitude_only", "joint", "legacy_unbounded")


def plan_from_proposal(facts, proposal):
    if proposal is None:
        return facts
    from datetime import datetime
    return apply_modification(facts, proposal["altitude_min_m"], proposal["altitude_max_m"],
                              datetime.fromisoformat(proposal["time_start"]),
                              datetime.fromisoformat(proposal["time_end"]))


def bounded_search(engine, facts, ctx, bounds, mode="joint", world=None, exhaustive=False):
    """Same candidate offsets/cost as main manuscript, with task bounds added.

    The no-adjust mode never calls this function. Time-only preserves the
    original altitude band, including when it exceeds an altitude ceiling.
    """
    world = world or engine.build_world(ctx)
    base = engine.assess(facts, ctx, world)
    base_conditions = {t.condition_text for t in base.conditions}
    bands = [(facts.altitude_min_m or 0., facts.altitude_max_m)] if mode == "time_only" else _candidate_bands(engine, facts)
    shifts = (0,) if mode == "altitude_only" else TIME_SHIFTS_MIN
    candidates = []
    filtered = 0
    for a, b in bands:
        for shift in shifts:
            if (a, b, shift) == (facts.altitude_min_m or 0., facts.altitude_max_m, 0):
                continue
            candidate = apply_modification(facts, a, b, facts.time_start + timedelta(minutes=shift),
                                           facts.time_end + timedelta(minutes=shift))
            if task_errors(facts, candidate, bounds):
                filtered += 1
                continue
            candidates.append((modification_cost(facts, a, b, shift, 0), a, b, shift))
    candidates.sort()
    best, examined = None, 0
    for lower_bound, a, b, shift in candidates:
        if not exhaustive and best is not None and lower_bound >= best["cost"]:
            break
        examined += 1
        candidate = apply_modification(facts, a, b, facts.time_start + timedelta(minutes=shift),
                                       facts.time_end + timedelta(minutes=shift))
        assessment = engine.assess(candidate, ctx, world)
        if assessment.missing or assessment.rejects or assessment.geometric:
            continue
        conditions = [t.condition_text for t in assessment.conditions if t.condition_text]
        new_conditions = [c for c in conditions if c not in base_conditions]
        cost = modification_cost(facts, a, b, shift, len(new_conditions))
        if best is None or cost < best["cost"]:
            best = {"time_start": candidate.time_start.isoformat(), "time_end": candidate.time_end.isoformat(),
                    "altitude_min_m": a, "altitude_max_m": b, "time_shift_min": shift,
                    "cost": cost, "conditions": new_conditions, "all_conditions": conditions}
    return best, {"candidates_after_task_filter": len(candidates), "task_filtered_candidates": filtered,
                  "candidates_examined": examined}


def assess_request(engine: RuleEngine, facts: RequestFacts, ctx: CaseContext, bounds: TaskBounds,
                   mode="joint") -> dict:
    if mode not in MODES:
        raise ValueError(mode)
    t0 = perf_counter()
    world = engine.build_world(ctx)
    a = engine.assess(facts, ctx, world)
    eligible = bool(a.geometric) and not a.rejects and not a.missing
    conditions = [t.condition_text for t in a.conditions if t.condition_text]
    result = {"mode": mode, "repair_eligible": eligible, "initial_trigger_ids": [t.constraint_id for t in a.triggers],
              "initial_reject_ids": [t.constraint_id for t in a.rejects],
              "initial_max_severity": a.separation.max_severity.value if a.separation else None,
              "conditions": conditions, "modification": None, "candidates_examined": 0}
    if a.missing:
        result.update(decision="ESCALATE", reason="missing_fields")
    elif a.rejects:
        result.update(decision="REJECT", reason="policy_reject")
    elif a.geometric:
        if mode == "no_adjust":
            result.update(decision="REJECT", reason="adjustment_disabled")
        else:
            if mode == "legacy_unbounded":
                proposal = search_modification(engine, facts, ctx, world)
            else:
                proposal, stats = bounded_search(engine, facts, ctx, bounds, mode, world)
                result.update(stats)
            result["modification"] = proposal
            if proposal is None:
                result.update(decision="REJECT", reason="no_feasible_candidate")
            else:
                conditions = list(dict.fromkeys(conditions + proposal.get("conditions", [])))
                result.update(decision="MODIFY", reason="verified_adjustment", conditions=conditions)
    elif a.conditions:
        result.update(decision="MODIFY", reason="outstanding_conditions")
    else:
        result.update(decision="APPROVE", reason="original_clear")
    # Task bounds are structured input known to the scheduler, and apply to
    # unchanged plans as well as searched alternatives. This check uses no
    # hidden reference facts. Out-of-bounds extraction therefore cannot obtain
    # automatic admission just because the regulatory checks are clear.
    if mode != "legacy_unbounded" and result["decision"] in ("APPROVE", "MODIFY"):
        proposed = plan_from_proposal(facts, result["modification"])
        violations = task_errors(facts, proposed, bounds)
        if violations:
            result.update(decision="REJECT", reason="task_bounds", scheduler_task_errors=violations)
    result["scheduler_ms"] = (perf_counter() - t0) * 1000
    return result
