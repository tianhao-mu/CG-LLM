from experiments.transport_supplement.language_pilot import application, as_case, CRITICAL, equivalent
from experiments.transport_supplement.simulation import generate_stream
from src.pipelines.prompts import extract_messages
from src.pipelines.regex_extract import regex_extract


def test_canonical_request_preserves_numeric_and_credential_fields():
    requests=generate_stream(900,12,'uniform','tight')
    for req in requests:
        req.request_en=application(req,'canonical')
        facts=regex_extract(req.request_en)
        assert all(equivalent(getattr(facts,f),getattr(req.facts,f)) for f in CRITICAL if f != "purpose")


def test_prompt_contains_no_design_or_decision_label():
    req=generate_stream(900,1,'uniform','tight')[0]
    req.request_en=application(req,'narrative')
    case=as_case(req)
    messages=extract_messages(case,'en')
    assert len(messages)==2
    assert 'UNLABELLED' not in messages[1]['content']
    assert 'gold' not in messages[1]['content']
    assert req.request_en in messages[1]['content']
    assert 'earliest_start' not in messages[1]['content']
