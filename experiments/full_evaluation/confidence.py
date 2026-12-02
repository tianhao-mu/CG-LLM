"""Calibration of actual reported confidence, retaining ties and missing confidence counts."""
from collections import defaultdict
from math import isfinite
from experiments.authorization_v3.evaluate import records,save_csv
from experiments.full_evaluation.primary import OUT,PROTOCOLS

def main():
    calibration=[]; threshold=[]; bins=[]
    for p in PROTOCOLS:
        if not p.label.endswith('_r0') or p.repeat!=0:continue
        path=OUT/(p.label+'.jsonl')
        if not path.exists():continue
        rows=records(path)
        if len(rows)!=624:continue
        vals=[]
        for r in rows:
            v=r['response'].get('confidence')
            if v is None or not isfinite(v):continue
            vals.append((v,int(r['score']['correct'])))
        if not vals or p.arm in ('regex','oracle'):
            calibration.append(dict(arm=p.arm,n=len(rows),n_confidence=0,ece_10=None,brier=None,aurc_tie_blocks=None))
            continue
        b=defaultdict(list);blocks=defaultdict(list)
        for v,y in vals:
            b[min(9,int(v*10))].append((v,y));blocks[v].append(y)
        ece=0
        for k,group in sorted(b.items()):
            mc=sum(v for v,y in group)/len(group);ma=sum(y for v,y in group)/len(group)
            ece+=len(group)*abs(mc-ma)
            bins.append(dict(arm=p.arm,bin_lower=k/10,bin_upper=(k+1)/10,n=len(group),mean_confidence=mc,accuracy=ma))
        retained=0;errors=0;aurc=0
        for v,outcomes in sorted(blocks.items(),reverse=True):
            retained+=len(outcomes);errors+=len(outcomes)-sum(outcomes)
            risk=errors/retained
            aurc+=(len(outcomes)/len(vals))*risk
            threshold.append(dict(arm=p.arm,confidence_threshold=v,retained=retained,total_with_confidence=len(vals),
                                  coverage_fraction_among_scored=retained/len(vals),selective_error=risk))
        calibration.append(dict(arm=p.arm,n=len(rows),n_confidence=len(vals),ece_10=ece/len(vals),
                                brier=sum((v-y)**2 for v,y in vals)/len(vals),aurc_tie_blocks=aurc))
    dest=OUT.parent/'summary';dest.mkdir(exist_ok=True)
    save_csv(dest/'confidence_metrics.csv',calibration);save_csv(dest/'confidence_bins.csv',bins)
    save_csv(dest/'confidence_coverage.csv',threshold)

if __name__=='__main__':main()
