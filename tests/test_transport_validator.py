from datetime import datetime, timedelta

from experiments.transport_supplement.validator import interval_gap, validate_plan


def setup():
    original = dict(time_start=datetime(2026, 12, 10, 10), time_end=datetime(2026, 12, 10, 10, 30),
                    altitude_min_m=40.0, altitude_max_m=60.0, mtow_kg=5.0,
                    purpose="infrastructure_inspection", operator_type="entity", commercial=True,
                    real_name_registered=True, operation_certificate=True, liability_insurance=True,
                    emergency=False, bvlos=False, lighting=True, prohibited_activity=False)
    coords = [[113.90, 22.55], [113.901, 22.55], [113.901, 22.551], [113.90, 22.551], [113.90, 22.55]]
    context = dict(area_coordinates=coords, submitted_at=datetime(2026, 12, 9, 11), approved_ops=[], temporary_zones=[])
    bounds = dict(earliest_start=datetime(2026, 12, 10, 9), latest_end=datetime(2026, 12, 10, 12),
                  min_altitude_m=20, max_altitude_m=120, min_band_m=20)
    return original, context, bounds


def op(context, **kwargs):
    d = dict(op_id="prior", coordinates=context["area_coordinates"], altitude_min_m=40,
             altitude_max_m=60, time_start=datetime(2026, 12, 10, 10, 50), time_end=datetime(2026, 12, 10, 11, 20))
    d.update(kwargs)
    return d


def test_interval_gap_touch_and_disjoint():
    assert interval_gap(1, 2, 2, 3) == 0
    assert interval_gap(4, 5, 1, 2) == 2
    assert interval_gap(1, 5, 2, 4) == 0


def test_unconstrained_complete_plan_valid():
    f, ctx, bounds = setup()
    assert validate_plan(f, f, ctx, bounds)["valid"]


def test_advisory_exact_boundary_and_below():
    f, ctx, bounds = setup()
    ctx["approved_ops"] = [op(ctx)]
    # Exactly 20 minutes clears the frozen 2x temporal advisory.
    assert validate_plan(f, f, ctx, bounds)["valid"]
    ctx["approved_ops"][0]["time_start"] -= timedelta(microseconds=1)
    assert not validate_plan(f, f, ctx, bounds)["valid"]


def test_strict_overlap_and_temporal_touch():
    f, ctx, bounds = setup()
    ctx["approved_ops"] = [op(ctx, time_start=f["time_start"], time_end=f["time_end"])]
    r = validate_plan(f, f, ctx, bounds)
    assert r["strict_overlap_count"] == 1
    ctx["approved_ops"][0]["time_start"] = f["time_end"]
    r = validate_plan(f, f, ctx, bounds)
    assert not r["valid"] and r["strict_overlap_count"] == 0


def test_vertical_exact_advisory_boundary():
    f, ctx, bounds = setup()
    ctx["approved_ops"] = [op(ctx, altitude_min_m=120, altitude_max_m=140,
                              time_start=f["time_start"], time_end=f["time_end"])]
    assert validate_plan(f, f, ctx, bounds)["valid"]
    ctx["approved_ops"][0]["altitude_min_m"] = 119.999
    assert not validate_plan(f, f, ctx, bounds)["valid"]


def test_task_windows_duration_and_height():
    f, ctx, bounds = setup()
    changed = dict(f, time_start=datetime(2026, 12, 10, 8), time_end=datetime(2026, 12, 10, 8, 20), altitude_min_m=10)
    r = validate_plan(f, changed, ctx, bounds)
    assert {"before_task_window", "task_duration_changed", "below_task_altitude"}.issubset(r["errors"])


def test_temp_zone_endpoint_is_open_for_overlap():
    f, ctx, bounds = setup()
    ctx["temporary_zones"] = [dict(zone_id="tz", coordinates=ctx["area_coordinates"],
                                    active_start=f["time_end"], active_end=f["time_end"]+timedelta(hours=1),
                                    alt_floor_m=0, alt_ceiling_m=200)]
    assert validate_plan(f, f, ctx, bounds)["valid"]
    ctx["temporary_zones"][0]["active_start"] -= timedelta(seconds=1)
    assert "active_zone:tz" in validate_plan(f, f, ctx, bounds)["errors"]


def test_filing_boundary_and_retained_conditions():
    f, ctx, bounds = setup()
    ctx["submitted_at"] = datetime(2026, 12, 9, 12)
    assert validate_plan(f, f, ctx, bounds)["valid"]
    ctx["submitted_at"] += timedelta(seconds=1)
    assert "filing_deadline" in validate_plan(f, f, ctx, bounds)["errors"]
    f["operation_certificate"] = None
    assert "credential:operation_certificate" in validate_plan(f, f, ctx, bounds)["errors"]


def test_changed_mission_is_not_a_valid_repair():
    f, ctx, bounds = setup()
    assert "task_fact_changed:purpose" in validate_plan(f, dict(f, purpose="other"), ctx, bounds)["errors"]
