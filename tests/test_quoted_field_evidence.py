import pytest

from src.pipelines.evidence_authorization import supported


def test_claim_records_verbatim_source_offsets():
    text = "过去拍过照片。现申请检查我方泵站。"
    quote = "检查我方泵站"
    values, spans = supported(text, "purpose", {"status":"stated", "options":[
        {"value":"infrastructure_inspection", "quotes":[quote]}]})
    assert values == ["infrastructure_inspection"]
    assert text[spans[0]["start"]:spans[0]["end"]] == quote


@pytest.mark.parametrize("record", [
    {"status":"stated", "options":[{"value":True, "quotes":["invented statement"]}]},
    {"status":"stated", "options":[{"value":"true", "quotes":["live search"]}]},
    {"status":"alternatives", "options":[{"value":True, "quotes":["live search"]}]},
    {"status":"unstated", "options":[{"value":True, "quotes":["live search"]}]},
])
def test_invalid_claim_rejected(record):
    with pytest.raises(ValueError):
        supported("live search or a drill", "emergency", record)


def test_both_live_readings_preserved():
    values, _ = supported("live search or a drill", "emergency", {"status":"alternatives", "options":[
        {"value":True,"quotes":["live search"]}, {"value":False,"quotes":["drill"]}]})
    assert values == [True, False]
