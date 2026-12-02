"""Score equivalent, explicitly investigated transport fields from each extraction only."""
import json
from pathlib import Path
from collections import defaultdict
from experiments.authorization_v3.traffic_replay import read_archive,SOURCE
from experiments.authorization_v3.evaluate import save_csv
from experiments.transport_supplement.schema import FlightRequest
from experiments.transport_supplement.language_pilot import equivalent
from src.pipelines.regex_extract import regex_extract
from src.policy.facts import RequestFacts

out=Path('results/full_evaluation/transport_support/language')
critical=json.loads((SOURCE/'config.json').read_text())['critical_fields']
old={r['case_id']:r for r in read_archive(SOURCE/'extractions.jsonl')}
final={r['case_id']:r for r in read_archive(out/'decisions.jsonl') if r['method']=='policy_sensitive_authorization'}
rows=[]
for data in read_archive(SOURCE/'requests.jsonl'):
    req=FlightRequest.model_validate(data);cid=req.case_id
    methods={'old_glm_fields':old[cid]['facts'],
             'strong_regex':regex_extract(req.request_en,'en').model_dump(mode='json'),
             'current_glm_fields':json.loads((out/'first_responses'/f'{cid}.json').read_text())['facts'],
             'policy_sensitive_authorization':final[cid]['final_report']['facts']}
    for m,rep in methods.items():
        facts=RequestFacts.model_validate(rep)
        for f in critical:
            passed=equivalent(getattr(facts,f),getattr(req.facts,f))
            rows.append(dict(case_id=cid,method=m,style=req.metadata['wording_style'],field=f,equal=passed))
import pandas as pd
df=pd.DataFrame(rows)
df.to_csv(out/'critical_fields.csv',index=False)
df.groupby(['method','field']).equal.agg(['sum','size']).to_csv(out/'critical_field_rates.csv')
by=df.groupby('method').equal.agg(['sum','size'])
by['all_15_correct']=df.groupby(['method','case_id']).equal.all().groupby('method').sum()
by.to_csv(out/'critical_field_totals.csv')
print(by)
