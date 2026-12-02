"""New synthetic experiment inputs, separate from the original benchmark."""
from datetime import datetime
from pydantic import BaseModel, Field
from src.policy.facts import CaseContext, RequestFacts


class TaskBounds(BaseModel):
    earliest_start: datetime
    latest_end: datetime
    min_altitude_m: float
    max_altitude_m: float
    min_band_m: float


class FlightRequest(BaseModel):
    case_id: str
    facts: RequestFacts
    context: CaseContext
    bounds: TaskBounds
    sequence_index: int
    metadata: dict = Field(default_factory=dict)
    request_en: str = ""
    request_zh: str = ""


def task_errors(original: RequestFacts, plan: RequestFacts, bounds: TaskBounds) -> list[str]:
    """Task feasibility filter used by the scheduler; independently rechecked later."""
    errors = []
    if plan.time_start is None or plan.time_end is None:
        return ["missing_time"]
    if plan.altitude_min_m is None or plan.altitude_max_m is None:
        return ["missing_altitude"]
    if plan.time_start < bounds.earliest_start:
        errors.append("before_earliest_start")
    if plan.time_end > bounds.latest_end:
        errors.append("after_latest_end")
    if plan.time_end - plan.time_start != original.time_end - original.time_start:
        errors.append("duration_changed")
    if plan.altitude_min_m < bounds.min_altitude_m - 1e-7:
        errors.append("below_task_altitude")
    if plan.altitude_max_m > bounds.max_altitude_m + 1e-7:
        errors.append("above_task_altitude")
    if plan.altitude_max_m - plan.altitude_min_m < bounds.min_band_m - 1e-7:
        errors.append("band_too_narrow")
    return errors
