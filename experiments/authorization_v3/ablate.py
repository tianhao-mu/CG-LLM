"""Offline method variants. Only the named oracle may access reference facts."""
from dataclasses import dataclass

from src.pipelines.base import engine_label
from src.pipelines.regex_extract import regex_extract
from src.policy.engine import RuleEngine
from src.policy.facts import CaseContext, RequestFacts


@dataclass(frozen=True)
class Application:
    language: str
    request_text: str
    context: CaseContext

    def text(self, lang):
        if lang != self.language:
            raise ValueError("Unexpected application language")
        return self.request_text


def plain_engine(facts, case, engine):
    result = engine.evaluate(facts, case.context)
    return {"decision": engine_label(result.decision), "engine": result.to_dict(), "facts": facts.to_json_dict(),
            "cited_articles":result.articles, "modification":result.modification}


def predict(case, lang, extracted, engines):
    from src.pipelines.grounded_authorization import decide_from_facts

    case = Application(lang, case.text(lang), case.context)
    facts = RequestFacts.model_validate(extracted)
    standard, time_engine, altitude_engine = engines

    def run(method, engine=standard, **options):
        return method, decide_from_facts(case, facts, engine, lang, **options)

    yield run("grounded")
    yield run("no_grounding", grounding=False)
    yield run("no_repair", repair=False)
    yield run("time_only", time_engine)
    yield run("altitude_only", altitude_engine)
    regex_facts = regex_extract(case.text(lang), lang)
    yield "regex_engine", plain_engine(regex_facts, case, standard)
    yield "regex_grounded", decide_from_facts(case, regex_facts, standard, lang)


def build_engines():
    return (RuleEngine(), RuleEngine(search_config={"allow_altitude_change": False}),
            RuleEngine(search_config={"time_shifts": (0,)}))
