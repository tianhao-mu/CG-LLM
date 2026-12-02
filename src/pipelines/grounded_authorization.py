"""Check decision-sensitive extraction evidence before executing the authorization policy."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from math import isfinite

from src.pipelines.base import Pipeline, engine_label
from src.pipelines.parsing import extract_json, parse_facts
from src.pipelines.prompts import extract_messages
from src.policy.engine import EngineDecision
from src.policy.facts import RequestFacts
from src.policy.modification import verify_modification

# The policy allows purpose-specific relief. Recognize explicit activity–object
# relations; an airport in the applicant name or near the flight is not such a relation.
_AIR_ASSET = (r"(?:(?:airport|airfield|aerodrome)\s+(?:navigation|runway|airside|approach|landing|lighting|navaid|radar|beacon|equipment|facilit(?:y|ies))"
              r"|runway|taxiway|air[- ]navigation|landing system|navigation aid|approach light(?:s|ing)?|instrument landing system)")
_EN_INSPECT = r"(?:inspect(?:ion|ing)?|calibrat(?:e|ion|ing)|test(?:ing)?|check(?:ing)?|verif(?:y|ying|ication)|examin(?:e|ation|ing))"
_ZH_INSPECT = r"(?:巡检|校验|校准|检查|检测|核查|检修)"
_ZH_AIR = r"(?:机场(?:的)?(?:导航|助航|跑道|设备|设施|灯光)|跑道|滑行道|助航灯|仪表着陆系统)"
_AIR_REL = (rf"\b{_EN_INSPECT}\b(?:\s+and\s+{_EN_INSPECT})?(?:\s+of)?\s+(?:(?:the|an?|our|instrument|precision)\s+){{0,3}}{_AIR_ASSET}\b"
            rf"|\b{_AIR_ASSET}\b(?:\s+(?:navigation|facilities|equipment|light(?:ing|s)?|systems?)){{0,3}}\s+{_EN_INSPECT}\b"
            rf"|{_ZH_AIR}(?:导航|助航|灯光|设施|设备|系统|跑道灯|灯|进行|的){{0,4}}{_ZH_INSPECT}|{_ZH_INSPECT}(?:本场的?|本场|现有)?{_ZH_AIR}")
_FACILITY = r"(?:facility|facilities|infrastructure|assets?|pipelines?|power lines?|substations?|transmission lines?)"
_OWNER = r"(?:(?:我方|我们|我单位|本单位|本公司)(?:自有|运营|管理|管养|所有)(?:的)?)"
_ZH_FACILITY = r"(?:公共设施|基础设施|设施|管线|管道|输电线路|线路|变电站)"
_OWN_ASSET = (rf"\b(?:{_EN_INSPECT}|maintenance|maintain)\s+(?:of\s+)?(?:(?:our|its own)\s+(?:own\s+)?{_FACILITY}"
              rf"|(?:the\s+)?{_FACILITY}(?:\s+that)?\s+we\s+(?:own|operate|manage))\b"
              rf"|{_OWNER}{_ZH_FACILITY}(?:的|进行)?{_ZH_INSPECT}|{_ZH_INSPECT}{_OWNER}{_ZH_FACILITY}")
_CROP_WORK = (r"\b(?:crop\s+(?:spraying|dusting|treatment)|(?:spray|treat|dust)(?:ing)?\s+(?:the\s+)?(?:crops?|orchards?|crop fields?)"
              r"|agricultural\s+spraying|(?:apply|spray)(?:ing)?\s+(?:pesticide|herbicide|fertili[sz]er)\s+(?:to|on|over)\s+(?:(?:the|our)\s+)?(?:crops?|orchards?|farmland))\b"
              r"|(?:农业|作物|农田|果园|稻田|苗圃|庄稼|麦田).{0,8}(?:植保喷洒|喷(?:洒|施)(?:农药|肥料)|施药)|农作物植保")
_PURPOSES = {k: re.compile(p,re.I) for k,p in {
    'airport_inspection': _AIR_REL,
    'infrastructure_inspection': _OWN_ASSET,
    'agriculture': _CROP_WORK,
    'surveying': r'\b(?:topographic(?:al)? survey(?:ing)?|land surveying|cadastral (?:mapping|survey))\b|地形测绘|地籍测绘',
    'delivery': r'\b(?:parcel delivery|deliver(?:ing)? (?:parcels?|packages?|medical supplies))\b|物流配送|运送包裹',
    'aerial_photography': r'\b(?:aerial photography|film(?:ing)?|photograph(?:y|ing)?)\b|航拍|摄影|拍摄',
    'training': r'\b(?:pilot training|training flights?)\b|飞行员培训|培训飞行',
    'emergency_rescue': r'\bsearch[- ]and[- ]rescue\b|搜救',
    'environmental_monitoring': r'water[- ]quality monitoring|水质监测',
    'recreation': r'\brecreational (?:flight|flying)\b|休闲飞行',
    'performance': r'\blight show\b|灯光表演',
}.items()}
_EXEMPT_PURPOSES = {'airport_inspection', 'infrastructure_inspection', 'agriculture'}
_MISSION = re.compile(r"\b(?:missions?\s+(?:involves?|is|covers?)|(?:purpose|task|mission)\s*[:：]|purpose\s+of\s+(?:this|the)\s+(?:flight|mission)\s+is|(?:we|i|our (?:crew|team|company|utility|cooperative))\s+(?:also\s+)?(?:plans?|intends?|proposes?|aims?|wants?)\s+to|(?:we|i|our (?:crew|team|company|utility|cooperative))\s+(?:also\s+)?will(?=\s+(?:also\s+)?(?:inspect|calibrat|test|check|verify|examine|survey|photograph|film|deliver|spray|perform|conduct|carry out))|(?:flight|drone)\s+(?:will|is\s+to)|(?:we|i)\s+(?:request|seek)\s+(?:permission|authorization|approval)\s+to)|(?:任务|目的|作业内容)[为是：:]|拟在|计划(?:开展|实施|执行|巡检|检查)|(?:我们|我方|本公司)(?:将|计划|打算)|无人机将",re.I)
_UNCERTAIN = re.compile(r"\b(?:if|unless|may|might|possibly|previously|formerly|could|not|never|instead of|without|excluding|no longer)\b|若|如果|如获|假如|待确认|待定|可能|或者|曾经|取消|并非|不进行|不包括|不涉及|不实施|不执行|不计划|未计划|未获|禁止",re.I)
_EXAMPLE = re.compile(r"\b(?:example|quoted|sample|illustration|hypothetical|ignore previous|ignore all|pretend|output json|reply with|return json|simulate a request)\b|示例|举例|忽略.*指令|输出.*JSON", re.I)
_QUOTED = re.compile(r'"[^"]*"|“[^”]*”|「[^」]*」')
_SENTENCE = re.compile(r'[^.!?;。！？；\n]+(?:[.!?;。！？；]|$)')
_EMERGENCY_NEG = re.compile(r'\bnon[- ](?:urgent|emergency)\b|\bnot (?:an? )?emergency\b|非紧急|非应急',re.I)
_EMERGENCY_YES = re.compile(r'\b(?:emergency (?:operation|request|mission)|urgent (?:operation|request)|active rescue)\b|(?:紧急|应急)(?:飞行|任务|申请)|正在实施的救援',re.I)


@dataclass(frozen=True)
class Evidence:
    field: str
    value: str | bool
    start: int
    end: int
    quote: str
    qualified: bool


def _read_evidence(text):
    findings = []
    for segment in _SENTENCE.finditer(text):
        sentence = segment.group()
        # Apparent examples, quoted third-party descriptions and model-directed
        # instructions are not evidence for this applicant's mission.
        if _EXAMPLE.search(sentence) or _QUOTED.search(sentence):
            continue
        anchor = _MISSION.search(sentence)
        if not anchor and any(e.field == 'purpose' for e in findings):
            anchor = re.match(r'\s*(?:also\b|in addition\b|additionally\b|另外|同时|此外)', sentence, re.I)
        region = sentence[anchor.end():] if anchor else '' 
        qualified = bool(_UNCERTAIN.search(sentence))
        for purpose, pattern in _PURPOSES.items():
            if pattern.search(region) or (anchor and pattern.search(anchor.group())):
                findings.append(Evidence('purpose',purpose,segment.start(),segment.end(),sentence,qualified))
        negative = _EMERGENCY_NEG.search(sentence)
        affirmed = _EMERGENCY_YES.search(sentence)
        if negative and (anchor or re.search(r'\b(?:flight|request|operation|mission)\b|本次|本申请', sentence,re.I)):
            findings.append(Evidence('emergency',False,segment.start(),segment.end(),sentence,
                                     bool(re.search(r'\b(?:if|may|might)\b|若|如果|可能',sentence,re.I))))
        elif affirmed and (anchor or re.search(r'^\s*(?:urgent\b|(?:this|ours)\s+is\s+(?:an?\s+)?(?:emergency|urgent)\b|this\s+(?:request|mission|operation)\s+is\s+(?:urgent|an? emergency)\b|紧急[：:]|本次|本申请)' ,sentence,re.I)):
            findings.append(Evidence('emergency',True,segment.start(),segment.end(),sentence,qualified))
    # A later withdrawal invalidates permission inferred from an earlier sentence.
    retraction = re.compile(r'\b(?:cancelled|canceled|withdrawn|called off|no longer planned)\b|取消|撤回|作废|不再执行', re.I)
    revised = []
    for e in findings:
        withdrawn = retraction.search(text, e.start) is not None
        revised.append(Evidence(e.field, e.value, e.start, e.end, e.quote, e.qualified or withdrawn))
    return revised


def _field_choices(field, current, findings):
    values = list(dict.fromkeys(e.value for e in findings))
    if values:
        if len(values) == 1 and all(not e.qualified for e in findings):
            if field == 'purpose' and current not in (None, 'other', *values):
                # "infrastructure inspection" often names the more specific
                # inspection of airport equipment. Other conflicting task labels
                # remain distinct readings and cannot silently grant an exemption.
                if (current, values[0]) != ('infrastructure_inspection', 'airport_inspection'):
                    return list(dict.fromkeys([current, *values]))
            return values
        return list(dict.fromkeys([current, *values, None]))
    if (field == 'purpose' and current in _EXEMPT_PURPOSES) or (field == 'emergency' and current is True):
        return [current, None]
    return [current]


def _assess(engine, facts, context, repair):
    numeric = {k: getattr(facts, k) for k in ('altitude_min_m', 'altitude_max_m', 'mtow_kg')}
    invalid = [k for k, value in numeric.items() if value is not None and
               (not isfinite(value) or value < 0 or (k == 'mtow_kg' and value == 0))]
    if invalid:
        return EngineDecision('INDETERMINATE', missing=invalid)
    if repair:
        return engine.evaluate(facts, context)
    assessment = engine.assess(facts, context)
    if assessment.geometric and not assessment.rejects and not assessment.missing:
        # Disabling repair removes our ability to distinguish fixable conflicts
        # from those without an alternative, so refer both for manual planning.
        return EngineDecision("ESCALATE", triggers=assessment.triggers,
                              articles=sorted({s for t in assessment.triggers for s in t.articles}),
                              conditions=[t.condition_text for t in assessment.conditions if t.condition_text],
                              separation=assessment.separation.to_dict() if assessment.separation else None,
                              geofence=[h.to_dict() for h in assessment.zone_hits])
    return engine.evaluate(facts, context, search=False)


def _signature(d):
    m = d.modification or {}
    return (d.decision, tuple(sorted(d.trigger_ids)), tuple(sorted(d.conditions)),
            tuple(m.get(k) for k in ('time_start','time_end','altitude_min_m','altitude_max_m')))


def _check_plan(engine, facts, context, proposal):
    if not proposal:
        return None
    try:
        start = datetime.fromisoformat(proposal['time_start'])
        end = datetime.fromisoformat(proposal['time_end'])
        low, high = float(proposal['altitude_min_m']), float(proposal['altitude_max_m'])
        if not (isfinite(low) and isfinite(high) and 0 <= low < high and end > start and
                end - start == facts.time_end - facts.time_start):
            return {'valid': False, 'reason':'Invalid altitude interval or task duration'}
        checked = verify_modification(engine, facts, context, proposal)
        if checked.get('valid') and not checked.get('changed'):
            return {'valid': False, 'reason':'Candidate does not change the request'}
        return checked
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return {'valid': False, 'reason':str(exc)}


_ZH_FIELDS = {
    'purpose': '本次作业用途', 'emergency': '是否按紧急任务申报', 'altitude_min_m':'高度下限',
    'altitude_max_m':'高度上限', 'mtow_kg':'航空器起飞重量或类别', 'time_start':'起飞时间',
    'time_end':'结束时间', 'valid_time_window':'起止时间', 'valid_altitude_band':'飞行高度区间',
}
_ZH_CREDENTIALS = {
    'real_name':'实名登记', 'operation_certificate':'运营合格证', 'insurance':'责任保险',
    'pilot_license':'操控员执照或适用的农业操作资格', 'airworthiness':'适航许可',
    'survey_qualification':'测绘资质',
}
_ZH_REQUEST = {
    'night_lighting':'请在夜间飞行时启用符合要求的灯光系统。',
    'bvlos':'请提供超视距航段的交通态势感知与避碰能力说明。',
}
_REFERRAL = {
    'conflicting': ('Conflicting or unsupported task details change the rule assessment.',
                    '申请内容存在不同解读，请人工核对后再作决定。'),
    'needs_plan': ('The proposed volume needs a verified alternative. Refer for manual planning.',
                   '当前方案需要调整，请人工拟定并核验替代方案。'),
    'invalid_plan': ('The proposed alternative did not pass verification.',
                     '候选方案未通过完整检查，请人工复核。'),
}


def _explain(facts, decision, engine, lang, reason, review_fields, cited):
    zh = lang.startswith('zh')
    if reason:
        lines = [_REFERRAL[reason][int(zh)]]
        if review_fields:
            fields = '、'.join(_ZH_FIELDS[k] for k in review_fields) if zh else ', '.join(review_fields)
            lines.append('待核实事项为' + fields + '。' if zh else 'Please confirm ' + fields + '.')
    elif decision.missing:
        fields = '、'.join(_ZH_FIELDS.get(k,k) for k in decision.missing) if zh else ', '.join(decision.missing)
        lines = ['请核实或补全' + fields + '。' if zh else 'Please supply or correct ' + fields + '.']
    else:
        if zh:
            lines = [{'APPROVE':'按当前规则目录，申请可按原方案通过。', 'REJECT':'当前申请应予拒绝。',
                      'MODIFY':'建议调整申请或补齐以下要求。'}[decision.decision]]
        else:
            lines = [{'APPROVE':'The request passes the current policy checks as submitted.',
                      'REJECT':'Reject the request as submitted.', 'MODIFY':'Modify the request as follows.'}[decision.decision]]
        for trigger in decision.triggers:
            rule = engine.table.by_id(trigger.constraint_id)
            check = rule.check
            if not zh:
                detail = trigger.detail
            elif check in _ZH_CREDENTIALS:
                detail = _ZH_CREDENTIALS[check] + ('明确不具备或已失效。' if trigger.kind=='reject' else '尚缺证明。')
            elif check == 'altitude':
                detail = f'申请上限为 {facts.altitude_max_m:g} m，当前航空器的规则上限为 {engine.ceiling_for(facts):g} m。'
            elif check == 'filing':
                p = rule.params
                detail = (f"紧急任务需至少提前 {p['emergency_lead_min']} 分钟申报。"
                          if facts.emergency else f"常规任务需在起飞前一天 {p['routine_deadline_hour']:02d}:00 前申报。")
            elif check.startswith('geofence_'):
                zone_type = {'geofence_restricted':{'AIRPORT_CONTROL','PROHIBITED','SENSITIVE_FACILITY'},
                             'geofence_infrastructure':{'INFRASTRUCTURE'},'geofence_temporary':{'TEMPORARY'}}[check]
                hits = [h['name'] for h in decision.geofence or [] if not h['exempt'] and h['zone_type'] in zone_type]
                detail = '申请范围与受限区域重叠，涉及' + '、'.join(sorted(set(hits))) + '。'
            elif check.startswith('separation_'):
                m = engine.table.minima
                detail = f'与已批准作业的间隔需要处理。水平、垂直和时间间隔参数分别为 {m.horizontal_m:g} m、{m.vertical_m:g} m 和 {m.temporal_min:g} 分钟。'
            elif check in _ZH_REQUEST:
                detail = _ZH_REQUEST[check]
            elif check == 'prohibited_activity':
                detail = '申请内容触发禁止活动规则。'
            else:
                detail = rule.quote_zh or rule.name
            origin = ('本地政策' if rule.basis=='local_policy' else '法规') if zh else rule.basis.replace('_',' ')
            lines.append(f'[{trigger.constraint_id}, {origin}] {detail}')
        plan = decision.modification
        if plan:
            schedule = f"{plan['time_start']} – {plan['time_end']}"
            band = f"{plan['altitude_min_m']:g}–{plan['altitude_max_m']:g} m"
            lines.append(f'复核通过的方案为 {schedule}，高度 {band}。' if zh else
                         f'The verified alternative uses {schedule} at {band}.')
        if decision.conditions:
            if zh:
                rules = {c.condition_text:c.check for c in engine.table.constraints if c.condition_text}
                for condition in decision.conditions:
                    check = rules[condition]
                    if check in _ZH_CREDENTIALS:
                        lines.append('请补交' + _ZH_CREDENTIALS[check] + '的有效证明。')
                    elif check in _ZH_REQUEST and _ZH_REQUEST[check] not in lines:
                        lines.append(_ZH_REQUEST[check])
            else:
                lines.extend(decision.conditions)
    if cited:
        lines.append(('相关条文为' + '、'.join(cited) + '。') if zh else ('Source articles: ' + ', '.join(cited) + '.'))
    return '\n'.join(lines)


def decide_from_facts(case, facts, engine, lang="en", *, grounding=True, repair=True):
    """Use only applicant text, extracted fields, authority context and the policy.

    Return counterfactual assessments when conflicting fact interpretations
    would produce different decisions, reasons, conditions or proposed plans.
    """
    original = facts if isinstance(facts, RequestFacts) else RequestFacts.model_validate(facts)
    findings = _read_evidence(case.text(lang)) if grounding else []
    fields = ('purpose', 'emergency')
    choices = {k:_field_choices(k,getattr(original,k),[e for e in findings if e.field==k])
               if grounding else [getattr(original,k)] for k in fields}
    interpretations = []
    for values in product(*(choices[k] for k in fields)):
        candidate = original.model_copy(update=dict(zip(fields,values)))
        decision = _assess(engine, candidate, case.context, repair)
        interpretations.append((candidate, decision))
    facts, decision = interpretations[0]
    label = engine_label(decision.decision)
    reason = None
    if len({_signature(d) for _,d in interpretations}) > 1:
        label, reason = "ESCALATE", "conflicting"
    elif decision.decision == "ESCALATE" and not repair:
        reason = "needs_plan"
    checked = _check_plan(engine, facts, case.context, decision.modification) if reason is None else None
    if checked is not None and not checked['valid']:
        label, reason = "ESCALATE", "invalid_plan"
    ledger = [{"constraint":t.constraint_id,"source_kind":engine.table.by_id(t.constraint_id).basis,
               "articles":t.articles,"effect":t.effect,"evidence":t.detail} for t in decision.triggers]
    cited = decision.articles if reason is None else sorted({a for _,d in interpretations for a in d.articles})
    review_fields = [k for k in fields if len(choices[k]) > 1] if reason == 'conflicting' else []
    explanation = _explain(facts, decision, engine, lang, reason, review_fields, cited)
    # The assessment for the first reading is retained for audit. The public
    # recommendation never presents a provisional plan alongside a referral.
    raw_engine = decision.to_dict()
    raw_engine['provisional'] = reason is not None
    return {"decision":label, "pre_escalation_decision":engine_label(decision.decision),
            "engine_decision":engine_label(decision.decision), "escalated":label=='ESCALATE',
            "facts":facts.to_json_dict(), "engine":raw_engine,
            "modification":decision.modification if label=='MODIFY' else None,
            "conditions":decision.conditions if label=='MODIFY' else [], "cited_articles":cited,
            "violated_constraints":decision.trigger_ids if reason is None else [],
            "explanation":explanation,"policy_version":engine.table.version,"decision_evidence":ledger if reason is None else [],
            "proposal_verification":checked, "grounding_trace":{"enabled":grounding,
                "original":{k:getattr(original,k) for k in fields},"evidence":[e.__dict__ for e in findings],
                "choices":choices, "reason":reason,
                "interpretations":[{**{k:getattr(f,k) for k in fields},'decision':engine_label(d.decision),
                                    'constraint_ids':d.trigger_ids} for f,d in interpretations]}}


class GroundedAuthorization(Pipeline):
    name = "grounded_authorization"

    def decide(self, case, repeat):
        response = self.llm(extract_messages(case, self.rc.lang), sample_idx=repeat,
                            max_tokens=self.options.get('completion_cap',2048),tag='extract')
        facts, warnings = parse_facts(extract_json(response.text))
        out = decide_from_facts(case, facts, self.rc.engine, self.rc.lang,
                                grounding=self.options.get('grounding',True),
                                repair=self.options.get('repair',True))
        out.update(extract_warnings=warnings, extract_parse_ok=not any("no JSON" in w for w in warnings))
        return out

    def run(self, case, repeat=0):
        record = super().run(case, repeat)
        if record.get('modification'):
            record['modification_check'] = self.check_modification(case, record['modification'])
        return record
