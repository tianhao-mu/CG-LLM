"""A stronger geometry-assisted language baseline using exact horizontal measurements."""
from __future__ import annotations
import argparse
import json

from experiments.authorization_v3.baseline import PromptCheckedBaseline
from experiments.authorization_v3.compare import stratified
from experiments.authorization_v3.extract import CAP, MODEL, OUT, groups, stream_jobs
from experiments.common import load_env
from src.geo.projection import polygon_lonlat_to_metric
from src.llm.providers import LLMClient
from src.pipelines.base import RunContext
from src.policy.engine import RuleEngine
from src.rag.hybrid import HybridRetriever


def measurements(case, engine):
    context=case.context
    footprint=polygon_lonlat_to_metric(context.area_coordinates)
    approved, geofences=engine.build_world(context)
    def values(other):
        return {"horizontal_gap_m":footprint.distance(other),
                "positive_area_intersection":footprint.intersection(other).area > 0.0}
    return {"approved_operations":[{"id":op.vid,**values(op.polygon)} for op in approved.approved],
            "nearby_zones":[{"name":z.name,"lower_m":z.alt_floor_m,"upper_m":z.alt_ceiling_m,**values(z.polygon)}
                             for z in geofences.zones if footprint.distance(z.polygon)<=6000]}


class GeometryAssisted(PromptCheckedBaseline):
    name = "glm_with_footprint_measurements"

    def decide(self, case, repeat):
        self.geometry = measurements(case,self.rc.engine)
        return super().decide(case,repeat)

    def llm(self,messages,**kwargs):
        if kwargs.get("tag")=="decide":
            messages[-1]["content"] += ("\nHorizontal measurements from the submitted polygon and the authority polygons "
                                       "(use these values in horizontal comparisons):\n"+json.dumps(self.geometry))
        return super().llm(messages,**kwargs)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split",choices=["dev_en","test_en"],required=True)
    args=ap.parse_args()
    load_env()
    path=OUT/"geometry_control"
    path.mkdir(exist_ok=True)
    # Complementary diagnostic: two IDs per recipe determined before viewing outcomes.
    cases=stratified(groups()[args.split],2)
    (path/(args.split+"_ids.json")).write_text(json.dumps([c.case_id for c in cases],indent=1))
    dest=path/(args.split+".jsonl")
    done={json.loads(s)["case_id"] for s in dest.read_text().splitlines()} if dest.exists() else set()
    client=LLMClient()
    engine=RuleEngine()
    retr=HybridRetriever(lang="en",mode="bm25")
    ctx=RunContext(client=client,model=MODEL,engine=engine,retriever=retr)
    def one(c):
        r=GeometryAssisted(ctx,completion_cap=CAP).run(c)
        if r["error"]:
            raise RuntimeError(r["error"])
        call,=r.pop("llm_calls")
        return {**r,"raw":call["response_text"],"cached":call["cached"],"finish_reason":call["finish_reason"]}
    with dest.open("a") as f:
        for r in stream_jobs((c for c in cases if c.case_id not in done),one,2):
            f.write(json.dumps(r,default=str,ensure_ascii=False)+"\n");f.flush()

if __name__=="__main__": main()
