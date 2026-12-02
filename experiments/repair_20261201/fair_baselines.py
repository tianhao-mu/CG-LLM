"""Research-policy-aware baselines; prompts contain no case labels or engine outputs."""
from __future__ import annotations

from experiments.repair_20261201.output_fixes import OutputTelemetry
from src.pipelines.baselines import LLMRulesRag
from src.pipelines.prompts import decide_messages, REACT_TOOLS
from src.pipelines.react import ReActAgent
from src.policy.modification import ALT_SHIFTS_M, TIME_SHIFTS_MIN


def research_policy(engine):
    """Human-readable implementation contract, derived only from frozen rule code."""
    return f"""Research operating policy (apply to every request, including the exceptions):
1. First check information completeness. If the maximum altitude, start/end time, or aircraft
mass/class is absent, or the interval is invalid, return ESCALATE. Credential omissions are
handled by the credential rule, not this essential-information gate. Do not infer credentials.
2. This study maps MTOW <0.25 kg to micro; 0.25-7 kg to light; >7-25 kg to small;
>25-150 kg to medium; >150 kg to large. If MTOW is present, use that mapping; otherwise
use the explicitly declared class. These are the study's operating classifications.
3. Real-name registration applies to all classes. The operator certificate applies to
non-micro entities except agricultural operations of micro/light/small/medium class.
Insurance applies to commercial operations or small/medium/large class. The pilot licence
applies to small/medium/large; for agriculture, a held agricultural operating certificate
is an alternative. Airworthiness applies to medium/large. Survey qualification applies
to surveying. Apply missing/explicit-negative effects only when the requirement applies.
4. First evaluate the request as submitted. Any triggered non-remediable REJECT rule
requires REJECT, even if a different request might pass. Severe separation overlap,
filing-deadline failure, and altitude beyond the modification margin are such rules.
5. Separation: compute the horizontal footprint distance and the vertical/time interval
gaps. Positive overlap in all three dimensions is HIGH or CRITICAL and requires REJECT.
Otherwise gaps strictly below 50 m AND 30 m AND 10 min give MEDIUM; gaps strictly below
100 m AND 60 m AND 20 min give LOW; otherwise NONE. Both MEDIUM and LOW require a
feasible changed time/altitude, even when the smaller minimum is met. Equality is not below.
6. A permitted purpose-based zone exemption cancels that zone violation. Respect the
listed exempt purposes and the active time of temporary zones. Touching only a boundary
is not a positive-area zone overlap. Night is [19:00,24:00) or [00:00,06:00).
7. If there is no non-remediable violation but a geometric trigger exists (within-margin
altitude, MEDIUM/LOW proximity, temporary zone), MODIFY requires a feasible alternative.
Keep footprint and duration unchanged. Search time shifts {TIME_SHIFTS_MIN} minutes;
use altitude shifts {ALT_SHIFTS_M} m after capping the requested maximum at the class
ceiling (micro 50 m, others 120 m). Preserve the resulting band thickness, with lower
altitude >=0 and upper altitude <=ceiling. Recheck every applicable rule for a candidate,
including filing deadline and night lighting. A candidate must have no non-remediable or
geometric trigger; missing-document/equipment conditions may remain attached. If no
candidate in this set works, REJECT. Do not return an unsupported promise to reschedule.
8. With no geometric/non-remediable trigger, any applicable document/equipment condition
gives MODIFY; no trigger gives APPROVE. Only triggered effects count: the presence of the
word REJECT anywhere in the rule catalog does not itself trigger REJECT.
These operating effects define the requested decision task. Regulation excerpts provide
provenance and do not replace the study's explicit numeric thresholds or effects.
"""


class FairBaseline(OutputTelemetry, LLMRulesRag):
    name = "llm_rules_rag_research_policy"

    def llm(self, messages, **kwargs):
        if kwargs.get("tag") == "decide":
            messages[0]["content"] = messages[0]["content"].replace(
                "Any REJECT effect -> REJECT; otherwise any MODIFY effect -> MODIFY; otherwise APPROVE.",
                "Evaluate applicable triggered effects using the research operating policy below.")
            messages[0]["content"] += "\n\n" + research_policy(self.rc.engine)
        return super().llm(messages, **kwargs)


class CappedReAct(OutputTelemetry, ReActAgent):
    pass


class FairReAct(OutputTelemetry, ReActAgent):
    name = "react_research_policy"

    def llm(self, messages, **kwargs):
        if kwargs.get("tag") == "react_0":
            messages[0]["content"] += ("\n\nComplete research rule catalog:\n" + self.rc.engine.table.rules_text("en")
                                       + "\n\n" + research_policy(self.rc.engine))
            messages[0]["content"] = messages[0]["content"].replace(
                "check_geofence(altitude_min_m,", "check_geofence(purpose, altitude_min_m,")
            messages[0]["content"] += "\nFor check_geofence, purpose is the task purpose read from the application, or null if absent."
        return super().llm(messages, **kwargs)

    def tool(self, case, name, args):
        if name == "check_geofence":
            self._purpose = args.get("purpose")
        return super().tool(case, name, args)


DEV_RECIPES = ["APPROVE_INFRA_INSPECTION", "APPROVE_AIRPORT_EXEMPT", "APPROVE_MICRO_INDIVIDUAL",
               "MODIFY_SEPARATION_HORIZONTAL", "BOUNDARY_SEPARATION_ADVISORY",
               "REJECT_SEPARATION_UNRESOLVABLE", "REJECT_SEPARATION_OVERLAP", "REJECT_ALTITUDE",
               "BOUNDARY_ALTITUDE_BEYOND", "REJECT_EMERGENCY_LATE", "REJECT_CREDENTIAL_NEGATIVE",
               "INCOMPLETE_REQUEST"]
