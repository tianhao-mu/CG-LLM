"""Independent plan checks for the synthetic transportation supplement.

No RuleEngine, SeparationEngine, or their interval/projection helpers are used.
Shapely and pyproj remain shared numerical dependencies, so this is an
independently implemented computational check, not independent legal validation.
The simulation uses no static geofence layer. Supplied temporary zones are checked.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache

from pyproj import Transformer
from shapely.geometry import Polygon


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _dt(value):
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


_PROJECT = Transformer.from_crs("EPSG:4326", "EPSG:4547", always_xy=True)


@lru_cache(maxsize=4096)
def _polygon_cached(coordinates):
    return Polygon([_PROJECT.transform(float(x), float(y)) for x, y in coordinates])


def _polygon(coordinates):
    return _polygon_cached(tuple(tuple(p) for p in coordinates))


def interval_gap(a, b, c, d):
    """Distance between two intervals, in the units supplied."""
    if b < c:
        return c - b
    if d < a:
        return a - d
    return 0.0


def pair_metrics(poly, lo, hi, start, end, other):
    """Exhaustive pair geometry; no spatial index can hide a pair."""
    other_poly = _polygon(_get(other, "coordinates"))
    other_start, other_end = _dt(_get(other, "time_start")), _dt(_get(other, "time_end"))
    other_lo, other_hi = _get(other, "altitude_min_m"), _get(other, "altitude_max_m")
    hgap = poly.distance(other_poly)
    vgap = interval_gap(lo, hi, other_lo, other_hi)
    tgap = max(0.0, (other_start - end).total_seconds(), (start - other_end).total_seconds()) / 60
    strict = (poly.intersection(other_poly).area > 0
              and min(hi, other_hi) > max(lo, other_lo)
              and min(end, other_end) > max(start, other_start))
    return {"op_id": _get(other, "op_id"), "horizontal_m": hgap,
            "vertical_m": vgap, "temporal_min": tgap, "strict_overlap": strict}


def validate_plan(original_facts, planned_facts, ctx, task_bounds,
                  thresholds=(50.0, 30.0, 10.0), advisory_factor=2.0):
    """Return validity within the documented simulation scope.

    Bounds can be a dict or Pydantic object with earliest_start, latest_end,
    min_altitude_m, max_altitude_m and min_band_m. Validity requires complete
    applicable credentials, no outstanding operational conditions, no active
    temporary-zone overlap, no hard/advisory proximity, and preserved task
    duration/identity. The 2x advisory band is intentionally blocking, matching
    the frozen study operating policy.
    """
    errors = []
    f, orig = planned_facts, original_facts
    needed = ("time_start", "time_end", "altitude_max_m")
    if any(_get(f, key) is None for key in needed):
        return {"valid": False, "errors": ["missing_plan_fields"], "min_gaps": None,
                "scope": "synthetic_no_static_geofences"}
    start, end = _dt(_get(f, "time_start")), _dt(_get(f, "time_end"))
    lo, hi = float(_get(f, "altitude_min_m") or 0), float(_get(f, "altitude_max_m"))
    if end <= start: errors.append("invalid_time_interval")
    if hi <= lo or lo < 0: errors.append("invalid_altitude_interval")
    if _get(orig, "time_start") is None or _get(orig, "time_end") is None:
        errors.append("missing_original_duration")
    elif end - start != _dt(_get(orig, "time_end")) - _dt(_get(orig, "time_start")):
        errors.append("task_duration_changed")
    if start < _dt(_get(task_bounds, "earliest_start")): errors.append("before_task_window")
    if end > _dt(_get(task_bounds, "latest_end")): errors.append("after_task_window")
    if lo < _get(task_bounds, "min_altitude_m"): errors.append("below_task_altitude")
    if hi > _get(task_bounds, "max_altitude_m"): errors.append("above_task_altitude")
    if hi - lo < _get(task_bounds, "min_band_m"): errors.append("insufficient_task_band")
    # Identity/capabilities cannot be repaired by silently rewriting them.
    unchanged = ("mtow_kg", "uas_class", "purpose", "operator_type", "commercial",
                 "real_name_registered", "operation_certificate", "pilot_license",
                 "agri_operating_certificate", "liability_insurance", "airworthiness_certificate",
                 "survey_qualification", "emergency", "bvlos", "daa_capability", "lighting",
                 "prohibited_activity")
    for key in unchanged:
        if _get(f, key) != _get(orig, key): errors.append("task_fact_changed:" + key)

    mass = _get(f, "mtow_kg")
    if mass is not None:
        mass = float(mass)
        cls = ("micro" if mass < 0.25 else "light" if mass <= 7 else
               "small" if mass <= 25 else "medium" if mass <= 150 else "large")
    else:
        cls = _get(f, "uas_class")
        cls = getattr(cls, "value", cls)
    if cls not in {"micro", "light", "small", "medium", "large"}:
        errors.append("missing_aircraft_class")
    if hi > (50 if cls == "micro" else 120): errors.append("altitude_ceiling")
    purpose = _get(f, "purpose")
    purpose = getattr(purpose, "value", purpose)
    agri = purpose == "agriculture"
    required = ["real_name_registered"]
    if cls != "micro" and _get(f, "operator_type") != "individual" and not (agri and cls != "large"):
        required.append("operation_certificate")
    if _get(f, "commercial") or cls in ("small", "medium", "large"):
        required.append("liability_insurance")
    if cls in ("small", "medium", "large"):
        if agri:
            if not (_get(f, "pilot_license") is True or _get(f, "agri_operating_certificate") is True):
                errors.append("credential:pilot_or_agricultural_certificate")
        else: required.append("pilot_license")
    if cls in ("medium", "large"): required.append("airworthiness_certificate")
    if purpose == "surveying": required.append("survey_qualification")
    errors.extend("credential:" + key for key in required if _get(f, key) is not True)
    if _get(f, "prohibited_activity"): errors.append("prohibited_activity")
    if _get(f, "bvlos") and _get(f, "daa_capability") is not True:
        errors.append("outstanding_bvlos_awareness")
    if _get(f, "lighting") is not True:
        t = start
        while t < end:
            if t.hour < 6 or t.hour >= 19:
                errors.append("outstanding_night_lighting")
                break
            t += timedelta(minutes=1)
    submitted = _dt(_get(ctx, "submitted_at"))
    deadline = (start - timedelta(minutes=30)) if _get(f, "emergency") else (
        datetime.combine((start - timedelta(days=1)).date(), datetime.min.time()).replace(hour=12))
    if submitted > deadline: errors.append("filing_deadline")
    if submitted > start: errors.append("operation_precedes_submission")
    poly = _polygon(_get(ctx, "area_coordinates"))
    if not poly.is_valid or poly.area <= 0:
        errors.append("invalid_polygon")
        return {"valid": False, "errors": errors, "min_gaps": None,
                "scope": "synthetic_no_static_geofences"}
    pairs = []
    for op in _get(ctx, "approved_ops", []):
        m = pair_metrics(poly, lo, hi, start, end, op)
        pairs.append(m)
        if m["strict_overlap"]:
            errors.append("strict_overlap:" + str(m["op_id"]))
        elif all(m[k] < advisory_factor * threshold for k, threshold in
                 zip(("horizontal_m", "vertical_m", "temporal_min"), thresholds)):
            errors.append("separation_or_advisory:" + str(m["op_id"]))
    for zone in _get(ctx, "temporary_zones", []):
        if purpose in _get(zone, "exempt_purposes", []): continue
        if min(end, _dt(_get(zone, "active_end"))) <= max(start, _dt(_get(zone, "active_start"))): continue
        if min(hi, _get(zone, "alt_ceiling_m", 10000)) <= max(lo, _get(zone, "alt_floor_m", 0)): continue
        if poly.intersection(_polygon(_get(zone, "coordinates"))).area > 0:
            errors.append("active_zone:" + str(_get(zone, "zone_id")))
    minima = {key: min((p[key] for p in pairs), default=None)
              for key in ("horizontal_m", "vertical_m", "temporal_min")}
    return {"valid": not errors, "errors": errors, "min_gaps": minima,
            "checked_operation_count": len(pairs), "strict_overlap_count": sum(p["strict_overlap"] for p in pairs),
            "scope": "synthetic_no_static_geofences", "advisory_factor": advisory_factor}
