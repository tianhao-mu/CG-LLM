"""Proactively resolve a task interpretation when it could change applicable requirements."""
from src.pipelines.base import Pipeline
from src.pipelines.conditional_authorization import fields_to_read
from src.pipelines.evidence_authorization import FIELDS, evidence_messages, resolve
from src.pipelines.grounded_authorization import _signature,decide_from_facts
from src.pipelines.parsing import extract_json,parse_facts
from src.pipelines.prompts import extract_messages


def policy_sensitive_fields(case,facts,engine,previous,lang):
    fields=fields_to_read(case,facts,engine,previous,lang)
    if 'purpose' in fields or previous['engine'].get('missing'):
        return fields
    # Purpose changes eligibility for relief, surveying credentials, or a zone exemption.
    # If those hypothetical policies have the same consequences, a second reading adds no
    # operational information. Each comparison uses the same aircraft, records and time.
    trace=previous['grounding_trace']
    live=trace['choices']['purpose']
    evidence=[e for e in trace['evidence'] if e['field']=='purpose']
    if (len(live)==1 and evidence and all(e['value']==live[0] and not e['qualified'] for e in evidence)):
        return fields
    purposes=['other','surveying','agriculture','airport_inspection','infrastructure_inspection']
    values=dict.fromkeys([facts.purpose,*purposes])
    signature=None
    for value in values:
        decision=engine.evaluate(facts.model_copy(update={'purpose':value}),case.context)
        key=_signature(decision)
        if signature is None:
            signature=key
        elif key!=signature:
            return [f for f in FIELDS if f=='purpose' or f in fields]
    return fields


class PolicySensitiveAuthorization(Pipeline):
    name='policy_sensitive_authorization'

    def decide(self,case,repeat):
        lang=self.rc.lang
        extraction=self.llm(extract_messages(case,lang),sample_idx=repeat,
                            max_tokens=self.options.get('completion_cap',2048),tag='extract')
        facts,warnings=parse_facts(extract_json(extraction.text))
        previous=decide_from_facts(case,facts,self.rc.engine,lang)
        fields=policy_sensitive_fields(case,facts,self.rc.engine,previous,lang)
        payload=None
        if fields:
            response=self.llm(evidence_messages(case.text(lang),fields),sample_idx=repeat,
                              max_tokens=1024,tag='source_evidence')
            payload=extract_json(response.text)
        return {**resolve(case,facts,self.rc.engine,lang,previous,fields,payload),'extract_warnings':warnings}
