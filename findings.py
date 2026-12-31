"""Generate the numeric takeaways directly from the final results, including limitations."""
from publication import OUT,MODELS,NAMES
from pathlib import Path
import pandas as pd
import json,numpy as np

def headline():
    effect=pd.read_csv(OUT/'contrasts.csv')
    summary=pd.read_csv(OUT/'summaries.csv')
    stats=pd.read_csv(OUT/'stability.csv')
    perf=pd.read_csv(OUT/'detection.csv')
    timing=pd.read_csv(OUT/'time_medians.csv')
    cards=summary[(summary.stage=='E3-8')&(summary.label==1)&(summary.k==5)].pivot(index=['dataset','algorithm'],columns='method',values='fidelity')
    at8=effect[effect.K==8]
    if len(at8)!=9:raise ValueError('Require every K=8 data and predictor cell')
    gbt=at8[at8.model=='GBT']
    diff=cards.stable-cards.plain
    rank=at8.loc[at8.change.idxmin()]
    metrics=stats[stats.stage=='E3-8']
    warnings=perf.loc[perf.fpr.idxmax()]
    selected=perf.loc[perf.f1.idxmax()]
    examples=summary[(summary.label==1)&(summary.stage=='E3-8')&(summary.k==5)&(summary.method=='stable')]
    e4=stats[stats.stage=='E4']
    local=pd.read_csv(OUT/'castle.csv')
    selected_class=examples.loc[examples.fidelity.idxmin()]
    text=['## Findings on the same 10,000 records per dataset','',
    f"Across the nine MLlib classifiers, one-bucket training at K=8 gave a median top-five Jaccard of {at8.E3.median():.3f}. Resampling only a 100-record background gave {at8.E1.median():.3f}. The largest loss occurred for {rank.dataset} {rank.model} ({rank.E1:.3f} to {rank.E3:.3f}). The median absolute gap between partition-background sampling and simple sampling was {abs(at8.E2-at8.E1).median():.3f}.",'',
    f"The size-matched control changed the interpretation. The median absolute difference between local training and equally sized random subsets was {abs(at8.E3-at8.control).median():.3f}. The median Jaccard of the three boosted-tree runs was {gbt.E3.median():.3f}. At this K, the median rule score was {metrics.rule_stability.median():.3f}.",'',
    f"Across the attack cards the median fidelity difference between stable and plain selection was {diff.median():+.3f}. The weakest held-out fidelity was {selected_class.fidelity:.1%} for {selected_class.dataset} {selected_class.algorithm}. Treat that card as a prompt for individual review. The highest observed false-alarm rate was {warnings.fpr:.1%} for {warnings.dataset} {warnings.algorithm}.",'',
    'Read the detection table before using the global cards. If a model misses threats, an accurate account of that model will repeat its mistakes. The cards express directions relative to the empirical reference population. They do not predict the effect of intervening on a live network.','']
    return chr(10).join(text)

def insert():
    target=OUT/'REPORT.md'
    md=target.read_text(encoding='utf8')
    if '## Findings on the same' not in md:
        idx=md.index('## ')
        md=md[:idx]+headline()+chr(10)+md[idx:]
    target.write_text(md,encoding='utf8')
if __name__=='__main__':insert()
