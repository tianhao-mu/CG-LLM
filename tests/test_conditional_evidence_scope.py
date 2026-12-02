from types import SimpleNamespace
from src.pipelines.conditional_authorization import fields_to_read
from src.policy.facts import RequestFacts


def test_conflicting_interpretations_are_read_outside_restricted_zones():
    case = SimpleNamespace(text=lambda lang: 'We inspect or spray crops.')
    trace = {'reason':'conflicting','choices':{'purpose':['agriculture','other'], 'emergency':[None]},'evidence':[]}
    prior = {'engine':{'geofence':[]},'grounding_trace':trace}
    assert fields_to_read(case,RequestFacts(),None,prior,'en') == ['purpose']


def test_shared_decision_in_ordinary_context_needs_no_additional_call():
    case = SimpleNamespace(text=lambda lang: 'We inspect the crops.')
    trace = {'reason':None,'choices':{'purpose':['agriculture','other'],'emergency':[None]},'evidence':[]}
    prior = {'engine':{'geofence':[]},'grounding_trace':trace}
    assert fields_to_read(case,RequestFacts(),None,prior,'en') == []
