from types import SimpleNamespace
from src.pipelines.policy_sensitive_authorization import policy_sensitive_fields
from src.policy.engine import EngineDecision
from src.policy.facts import RequestFacts

def context():
    app=SimpleNamespace(text=lambda lang:'Applicant asks for a slot.',context=object())
    trace={'reason':None,'choices':{'purpose':['other'],'emergency':[None]},'evidence':[]}
    return app, {'engine':{'geofence':[]},'grounding_trace':trace}

def test_uncertain_mission_is_reviewed_if_it_may_change_credentials():
    app,pre=context()
    engine=SimpleNamespace(evaluate=lambda facts,ctx: EngineDecision('MODIFY' if facts.purpose=='surveying' else 'APPROVE'))
    assert policy_sensitive_fields(app, RequestFacts(purpose='other'), engine, pre, 'en')==['purpose']

def test_no_model_reread_for_outcome_invariant_task_types():
    app,pre=context()
    engine=SimpleNamespace(evaluate=lambda facts,ctx: EngineDecision('APPROVE'))
    assert policy_sensitive_fields(app, RequestFacts(purpose='other'), engine, pre, 'en')==[]
