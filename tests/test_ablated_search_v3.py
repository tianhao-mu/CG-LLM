"""Isolate search dimensions at two policy boundaries on development fixtures."""
import pytest
from src.benchmark.schema import load_cases
from experiments.authorization_v3.ablate import build_engines
from experiments.common import ROOT


@pytest.mark.parametrize(
    "recipe,successful_arm",
    [("BOUNDARY_ALTITUDE_MARGIN", "altitude"), ("MODIFY_TEMPORARY_ZONE", "time")],
)
def test_search_dimension_is_really_locked(recipe, successful_arm):
    standard, time_only, altitude_only = build_engines()
    cases = load_cases(ROOT / "data/benchmark/v1_2/cases.jsonl", split="dev", recipes=[recipe])
    assert cases
    for case in cases:
        facts = case.gold.request_facts()
        joint = standard.evaluate(facts, case.context)
        time = time_only.evaluate(facts, case.context)
        altitude = altitude_only.evaluate(facts, case.context)
        assert joint.modification == case.gold.modification
        successful, blocked = (time, altitude) if successful_arm == "time" else (altitude, time)
        assert successful.modification == joint.modification
        assert blocked.decision == "REJECT" and blocked.modification is None
        if successful_arm == "time":
            assert time.modification["altitude_min_m"] == facts.altitude_min_m
            assert time.modification["altitude_max_m"] == facts.altitude_max_m
            assert time.modification["time_shift_min"] != 0
        else:
            assert altitude.modification["time_shift_min"] == 0
            assert altitude.modification["altitude_max_m"] < facts.altitude_max_m
