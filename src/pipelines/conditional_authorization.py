"""Read the source for unresolved discrepancies that affect a policy assessment."""
from src.pipelines.base import Pipeline
from src.pipelines.evidence_authorization import FIELDS, evidence_messages, resolve, scope_for
from src.pipelines.grounded_authorization import decide_from_facts
from src.pipelines.parsing import extract_json, parse_facts
from src.pipelines.prompts import extract_messages


def fields_to_read(case, facts, engine, previous, lang):
    fields = scope_for(case, facts, engine, previous, lang)
    trace = previous['grounding_trace']
    # A discrepancy can affect credentials or a proposed plan outside a restricted zone.
    if trace['reason'] == 'conflicting':
        fields = [f for f in FIELDS if f in fields or len(trace['choices'][f]) > 1]
    return fields


class ConditionalAuthorization(Pipeline):
    name = 'conditional_authorization'

    def decide(self, case, repeat):
        lang = self.rc.lang
        extraction = self.llm(extract_messages(case, lang), sample_idx=repeat,
                              max_tokens=self.options.get('completion_cap', 2048), tag='extract')
        facts, warnings = parse_facts(extract_json(extraction.text))
        previous = decide_from_facts(case, facts, self.rc.engine, lang)
        fields = fields_to_read(case, facts, self.rc.engine, previous, lang)
        answer = None
        if fields:
            reply = self.llm(evidence_messages(case.text(lang), fields), sample_idx=repeat,
                             max_tokens=1024, tag='source_evidence')
            answer = extract_json(reply.text)
        return {**resolve(case, facts, self.rc.engine, lang, previous, fields, answer),
                'extract_warnings': warnings}
