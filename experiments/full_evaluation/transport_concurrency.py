"""Measured concurrent traffic-separation lookups on one local read-only index."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import pandas as pd

from experiments.bench_scalability import synthetic_ops
from src.airspace.separation import SeparationEngine

OUT=Path('results/full_evaluation/transport_support/scalability')
CL=(1,4,8)
rows=[]
for seed in range(3):
    ops=synthetic_ops(10000,seed=seed)
    queries=synthetic_ops(120,seed=300+seed)
    engine=SeparationEngine(ops,use_index=True)
    def one(i):
        started=perf_counter()
        report=engine.assess(queries[i])
        elapsed=(perf_counter()-started)*1000
        signature=hashlib.sha256(json.dumps(sorted((p.to_dict() for p in report.conflicts),
                               key=lambda x:x['other_id']),sort_keys=True).encode()).hexdigest()
        return elapsed,signature
    one(0)
    reference=[one(i)[1] for i in range(len(queries))]
    for offset in range(3):
        ordering=CL[(seed+offset)%3:]+CL[:(seed+offset)%3]
        for workers in ordering:
            with ThreadPoolExecutor(workers) as pool:
                # Each worker submits its next request only after the previous response.
                # The timed service latency excludes digesting/serialization; the batch wall
                # time, and hence throughput, includes concurrent assertion and trace capture.
                def worker(j):
                    return [(i,*one(i)) for i in range(j,len(queries),workers)]
                tic=perf_counter()
                batches=list(pool.map(worker,range(workers)))
                wall=perf_counter()-tic
            for batch in batches:
                for i,ms,digest in batch:
                    assert digest==reference[i]
                    rows.append(dict(seed=seed,repeat=offset,workers=workers,query=i,ms=ms,
                          digest=digest,identical=True,wall_s=wall,queries_per_second=len(queries)/wall))
pd.DataFrame(rows).to_csv(OUT/'concurrent_queries.csv',index=False)
df=pd.DataFrame(rows)
agg=df.groupby('workers').agg(n=('query','size'),median_service_ms=('ms','median'),
                              p95_service_ms=('ms',lambda x:x.quantile(.95)))
rounds=df.drop_duplicates(['seed','repeat','workers'])
agg['median_queries_per_second']=rounds.groupby('workers').queries_per_second.median()
agg.to_csv(OUT/'concurrent_summary.csv')
(OUT/'concurrent_manifest.json').write_text(json.dumps(dict(indexed_operations=10000,seeds=[0,1,2],
     queries_per_seed=120,repeats=3,ordering='rotating Latin square',query_load='closed loop; interleaved identical query set; no external service or implicit additional arrivals',
     script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
print(agg,flush=True)
