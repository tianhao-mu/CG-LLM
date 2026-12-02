from datetime import datetime, timedelta

import pytest

from experiments.authorization_v3.grounding_challenge import CHALLENGE, inputs
from src.pipelines.grounded_authorization import GroundedAuthorization, _check_plan, decide_from_facts
from src.pipelines.registry import METHODS
from src.policy.engine import RuleEngine


@pytest.fixture
def engine():
    return RuleEngine(geofence_path=None)


@pytest.mark.parametrize('lang,zone,extracted,text,expected', CHALLENGE)
def test_handwritten_evidence_gate(engine, lang, zone, extracted, text, expected):
    case, facts = inputs(zone, extracted, text)
    result = decide_from_facts(case, facts, engine, lang)
    if expected == 'REJECT':
        assert result['decision'] in {'REJECT','ESCALATE'}
    else:
        assert result['decision'] == expected
    assert all(text[e['start']:e['end']] == e['quote'] for e in result['grounding_trace']['evidence'])
    if result['decision'] == 'ESCALATE':
        assert result['modification'] is None
    if lang == 'zh':
        assert any('\u4e00' <= ch <= '\u9fff' for ch in result['explanation'])


def test_irrelevant_uncertainty_preserves_coverage(engine):
    case, facts = inputs('none','airport_inspection','The request does not specify its mission.')
    result = decide_from_facts(case, facts, engine)
    assert result['decision']=='APPROVE'
    assert len(result['grounding_trace']['interpretations'])==2


def test_withdrawn_plan_over_two_sentences(engine):
    case, facts = inputs('airport','airport_inspection',
                        'We will inspect the runway lights. That task has since been cancelled.')
    assert decide_from_facts(case, facts, engine)['decision']=='ESCALATE'


@pytest.mark.parametrize('lang,text,expected', [
    ('en','This is an emergency request due to a current incident.','APPROVE'),
    ('zh','本次为紧急飞行，需立即处置。','APPROVE'),
    ('en','This request is non-emergency.','REJECT'),
    ('zh','本次飞行为非紧急任务。','REJECT'),
    ('en','This flight could become urgent if another incident occurs.','ESCALATE'),
])
def test_emergency_only_changes_rule_with_warrant(engine,lang,text,expected):
    case, facts = inputs('none','other',text)
    case.context.submitted_at=facts.time_start - timedelta(hours=2)
    facts.emergency=True
    assert decide_from_facts(case,facts,engine,lang)['decision']==expected


@pytest.mark.parametrize('key,val', [('altitude_min_m',-5), ('altitude_max_m',float('nan')), ('mtow_kg',float('inf'))])
def test_nonphysical_facts_return_for_correction(engine,key,val):
    case, facts = inputs('none','other','We will film the park.')
    result=decide_from_facts(case, facts.model_copy(update={key:val}), engine)
    assert result['decision']=='ESCALATE'
    assert key in result['engine']['missing']


def test_repair_requires_changed_candidate_and_same_duration(engine):
    case, facts=inputs('none','other','本次任务为航拍。')
    facts.altitude_max_m=135
    result=decide_from_facts(case,facts,engine,'zh')
    assert result['decision']=='MODIFY' and result['proposal_verification']['valid']
    assert '135 m' in result['explanation'] and '120 m' in result['explanation']
    assert '相关条文' in result['explanation']
    assert set(result['cited_articles'])==set(result['decision_evidence'][0]['articles'])
    assert decide_from_facts(case,facts,engine,repair=False)['decision']=='ESCALATE'
    plan=result['modification']
    shorter=dict(plan,time_end=(datetime.fromisoformat(plan['time_end'])-timedelta(minutes=3)).isoformat())
    assert not _check_plan(engine,facts,case.context,shorter)['valid']
    assert not _check_plan(engine,facts,case.context,dict(plan,altitude_max_m=float('inf')))['valid']
    assert not _check_plan(engine,facts,case.context,dict(plan,altitude_max_m=135))['valid']


def test_registry_exposes_protocol():
    assert METHODS['grounded_authorization'] is GroundedAuthorization
