import pytest

from src.benchmark.generator import Generator, rect
from src.benchmark.perturb import rerender
from src.benchmark.templates import altitude_values
from src.pipelines.regex_extract import regex_extract
from src.policy.facts import CaseContext, RequestFacts


@pytest.mark.parametrize(('band','feet','stored'), [
    ((20, 90), (66, 295), (20.12, 89.92)),
    ((20, 60), (66, 196), (20.12, 59.74)),
    ((0, 60), (0, 196), (0.0, 59.74)),
])
def test_whole_foot_band_not_shrunk_again_at_generation_or_rerender(band, feet, stored):
    generator = Generator(seed=359)
    draft = generator.base()
    draft.facts.update(altitude_min_m=band[0], altitude_max_m=band[1])
    original = RequestFacts.model_validate(draft.facts)
    assert altitude_values(original, 'ft') == feet
    ctx = CaseContext(case_id='regression', area_coordinates=rect(draft.cx, draft.cy, draft.w, draft.h),
                      submitted_at=draft.submitted_at)
    target = generator.engine.evaluate(original, ctx).decision
    for unit in ('m', 'ft'):
        case = generator.finalize('render-regression', target, draft, {'alt_unit': unit})
        assert case is not None
        results = [rerender(case, generator.engine, 'feet', {'alt_unit':'ft'}, 12)]
        if unit == 'ft':
            results.append(case)
        for result in results:
            assert result is not None
            assert (result.gold.facts['altitude_min_m'], result.gold.facts['altitude_max_m']) == stored
            for lang in ('en', 'zh'):
                visible = regex_extract(result.text(lang), lang)
                assert (visible.altitude_min_m, visible.altitude_max_m) == stored
