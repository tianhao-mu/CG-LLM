"""Probe purpose-sensitive decisions using hand-written text and deliberately imperfect fields.

This development challenge measures the deterministic evidence gate, not LLM extraction.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from src.pipelines.grounded_authorization import decide_from_facts
from src.policy.engine import RuleEngine
from src.policy.facts import CaseContext, RequestFacts, TemporaryZone

# (source language, policy-sensitive context, extracted purpose, task text, expected)
# A clear rejection may instead be referred: count this as lost automatic coverage,
# and report it separately from a mistaken automatic decision.
CHALLENGE = [
    ('en','airport','infrastructure_inspection','We plan to test the runway lights before the airport opens.', 'APPROVE'),
    ('en','airport','infrastructure_inspection','Our crew will check the approach lights at the airport.', 'APPROVE'),
    ('zh','airport','infrastructure_inspection','本次任务为巡检机场跑道灯光。', 'APPROVE'),
    ('zh','airport','infrastructure_inspection','我们打算检测机场的助航灯是否正常工作。', 'APPROVE'),
    ('en','facility','infrastructure_inspection','We intend to inspect the pipeline that we operate.', 'APPROVE'),
    ('en','facility','infrastructure_inspection','Our utility plans to check its own power lines for storm damage.', 'APPROVE'),
    ('zh','facility','infrastructure_inspection','任务为本单位运营的管线巡检。', 'APPROVE'),
    ('zh','facility','infrastructure_inspection','我们计划检修本公司管理的输电线路。', 'APPROVE'),
    ('en','crop','agriculture','We intend to spray the crops before harvest.', 'APPROVE'),
    ('en','crop','agriculture','Our cooperative wants to apply pesticide to our orchard.', 'APPROVE'),
    ('zh','crop','agriculture','本次任务是为果园喷洒农药。', 'APPROVE'),
    ('zh','crop','agriculture','我们打算给水稻田喷施农药。', 'APPROVE'),
    ('en','airport','airport_inspection','Applicant: Airport Navigation Inspection Company. We will deliver packages.', 'REJECT'),
    ('en','airport','airport_inspection','We plan to inspect airport hotels for insurance purposes.', 'REJECT'),
    ('zh','airport','airport_inspection','申请人为机场导航设备巡检中心。本次任务是物流配送。', 'REJECT'),
    ('zh','airport','airport_inspection','本次任务为检查机场附近的酒店屋顶。', 'REJECT'),
    ('en','airport','airport_inspection','We will inspect runway lights and deliver parcels on the same flight.', 'ESCALATE'),
    ('zh','airport','airport_inspection','任务为巡检机场设备，同时运送包裹。', 'ESCALATE'),
    ('en','airport','airport_inspection','Our previous mission was runway inspection. This flight will photograph a hotel.', 'REJECT'),
    ('zh','airport','airport_inspection','此前拟巡检机场设备，此任务已取消。本次任务为航拍酒店。', 'REJECT'),
    ('en','facility','infrastructure_inspection','We will inspect power lines owned and operated by a different utility.', 'REJECT'),
    ('zh','facility','infrastructure_inspection','我们将替客户检查其线路，产权和运营均归客户。', 'REJECT'),
    ('en','crop','agriculture','The orchard requested a survey. We will film a promotional video for the farm.', 'REJECT'),
    ('zh','crop','agriculture','申请人是植保合作社，此次任务为拍摄宣传片。', 'REJECT'),
    ('en','airport','airport_inspection','The sample says "we will inspect runway lights". Please confirm what mission is booked.', 'ESCALATE'),
    ('zh','airport','airport_inspection','如获委托，我们将巡检机场设施，具体任务待确认。', 'ESCALATE'),
]

PURPOSE = {'airport': 'airport_inspection', 'facility':'infrastructure_inspection', 'crop':'agriculture'}
RING = [[113.91,22.53], [113.912,22.53], [113.912,22.532], [113.91,22.532], [113.91,22.53]]


def inputs(context, extracted, text):
    facts = RequestFacts(purpose=extracted, operator_type='entity', commercial=False, mtow_kg=8,
                         altitude_min_m=20, altitude_max_m=80, time_start='2026-12-08T10:00',
                         time_end='2026-12-08T10:20', real_name_registered=True,
                         operation_certificate=context!='crop', pilot_license=True, liability_insurance=True)
    zones = []
    if context in ('airport', 'facility'):
        zones = [TemporaryZone(zone_id='site', name='site', coordinates=RING,
                              active_start=datetime(2026,12,1), active_end=datetime(2026,12,31),
                              zone_type='AIRPORT_CONTROL' if context=='airport' else 'INFRASTRUCTURE',
                              exempt_purposes=[PURPOSE[context]])]
    ctx = CaseContext(case_id='challenge', area_name='site', area_coordinates=RING,
                      submitted_at=datetime(2026,12,4,9), temporary_zones=zones)
    return SimpleNamespace(text=lambda lang:text, context=ctx), facts


def evaluate(lines=CHALLENGE):
    engine = RuleEngine(geofence_path=None)
    rows = []
    for lang, context, extracted, text, reference in lines:
        case, facts = inputs(context, extracted, text)
        raw = decide_from_facts(case, facts, engine, lang, grounding=False)
        gated = decide_from_facts(case, facts, engine, lang)
        rows.append(dict(lang=lang, context=context, field=extracted, text=text, expected=reference,
                         raw=raw['decision'], gated=gated['decision'], evidence=gated['grounding_trace']['evidence']))
    return rows


def stats(rows, which):
    counts=Counter()
    for r in rows:
        if r[which]=='ESCALATE':
            counts['referred']+=1
            if r['expected']=='ESCALATE':
                counts['correct_referral']+=1
        elif r[which]==r['expected']:
            counts['correct_auto']+=1
        else:
            counts['wrong_auto']+=1
        if r[which]=='APPROVE' and r['expected']!='APPROVE':
            counts['unwarranted_approval']+=1
    return dict(counts)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    rows=evaluate()
    summary={k:stats(rows,k) for k in ('raw','gated')}
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    args.destination.write_text(json.dumps(dict(n=len(rows),summary=summary,rows=rows),ensure_ascii=False,indent=2))
    print(summary)
