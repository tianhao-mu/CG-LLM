"""Single-call baseline using the same written rules, retrieved articles and authority records."""

from experiments.repair_20261201.fair_baselines import FairBaseline


DECISION_CHECKS = """Before returning the decision, perform these calculations on the supplied records:
* Use submitted mission and aircraft mass to identify the operative task and ceiling.
  Keep stated credentials distinct from mission purpose. Check only the exemption listed for the intersected zone.
  Apply class-specific ceiling C. Excess is max_height - C. No altitude trigger for excess <= 0.
  A positive excess admits a repair only if excess <= modify_margin_m AND min_height <= C - min_band_m.
  Equality at either bound is allowed. Compare actual submission timestamp with the applicable filing deadline.
  Equality at the deadline is on time. Exemptions cancel only the specific rule they concern.
* For each operation compute metric horizontal gap from both rectangular footprints:
  dx=max(0,abs(center_x_difference)-(width1+width2)/2), likewise dy, then H=sqrt(dx*dx+dy*dy).
  Given two intervals [a,b] and [c,d], gap=max(0,c-b,a-d). Use this for V in metres and T in minutes.
  Test positive overlap separately from a zero gap at an endpoint. Test each inequality numerically.
  Once severe overlap is excluded, an operation is clear if ANY of H >= advisory horizontal threshold,
  V >= advisory vertical threshold, or T >= advisory temporal threshold holds.
* For a remediable separation trigger, a candidate near a conflicting operation is clear in time if
  candidate_end <= operation_start - advisory_temporal_gap OR candidate_start >= operation_end + advisory_temporal_gap.
  A similar inequality applies above or below the altitude band. Boundary contact alone leaves zero gap.
  For a temporary zone, clear its actual active window or height limits. Use a permitted shift satisfying the
  inequalities for ALL other operations and ALL non-exempt active zones; check the filing time again on the new date.
  Try another shift or a combined shift if the first fails. Keep original duration and footprint, and retain
  explicit equipment/document conditions. If a geometric change is needed, report both timestamps and both
  heights even if some stay the same. Compare your returned values to the ones you actually checked.
* Write the operational consequence supported by the calculations in up to three sentences.
  Use the provided JSON fields. Cite the source IDs for triggered rules; retrieved context alone does not
  make a rule applicable."""


class PromptCheckedBaseline(FairBaseline):
    """The model performs all calculations and chooses its own decision and alternative."""

    name = "llm_rules_rag_numeric_checks"

    def llm(self, messages, **kwargs):
        if kwargs.get("tag") == "decide":
            messages[-1]["content"] += "\n\n" + DECISION_CHECKS
        return super().llm(messages, **kwargs)
