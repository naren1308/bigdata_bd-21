"""Build a standalone report with embedded charts and all class cards."""
from pathlib import Path
import json,base64,re,html
from datetime import datetime
import markdown
import numpy as np
import pandas as pd
from publication import OUT,NAMES,MODELS
from manuscript import table
from mllib import ROOT
from audit_mllib import digest

def appendix():
    trials=pd.read_csv(OUT/'trials.csv')
    data=pd.read_csv(OUT/'stability.csv')
    samples=pd.read_csv(OUT/'samples.csv')
    cards=pd.read_csv(OUT/'summaries.csv')
    controls=json.loads(Path('results/E4/comparison.json').read_text())
    details=[]
    for kind in MODELS:
        scores=controls[kind]
        for i,k in enumerate([2,4,8]):
            details.append(dict(kind=kind.upper(),k=k,flip=int(round(scores['flips'][i]*10000)),accuracy=scores['metrics'][i][0],auc=scores['metrics'][i][1],
                                j5=np.mean(scores['pairs']['5'],0)[0],j10=np.mean(scores['pairs']['10'],0)[0]))
    e4=pd.DataFrame(details)
    e4.to_csv(OUT/'control.csv',index=False)
    rows=['## Evaluation sample and partition controls','',
          table(samples,dict(dataset='Dataset',fit='Fit',validation='Validation',evaluation='Evaluated',alerts='Attacks',width='Columns',unique_vectors='Distinct',seen_feature_vectors='Also in fit')),'',
          'Record identity and feature equality differ. The last two columns count distinct transformed vectors among the alerts and alerts identical to at least one training vector. IDs were separated before scaling. Repeat vectors and random collection-day splits can make detection look easier.','',
          'The CIC fit uses the complete stratified training side after withholding validation. We reserved 70% of 2,830,743 records for training and validation together. The remaining 849,223 test records supplied the fixed evaluation sample. The explanation budget is separate. The UNSW mirror names the 175,341-row training side test.csv and the 82,332-row testing side train.csv. Official NSL train and test files supplied 125,973 and 22,544 rows.','',
          '### Where repartitioning matters','',
          'With a frozen scoring function the maximum absolute contribution difference was zero across 2, 4 and 8 Spark partitions. For the independent full-training NSL benchmark the flip count uses 2 as its reference. The final two columns aggregate the three pairwise comparisons per model.','',
          table(e4,dict(kind='Estimator',k='Partitions',flip='Changed decisions',accuracy='Accuracy',auc='ROC AUC',j5='Mean J5',j10='Mean J10')),'',
          'The control shows the effect of the execution layout after fitting again on all training rows. The same result cannot be inferred from a local fit on a smaller partition.','',
          '### Runtime checks','',
          'Times below are medians of three repetitions in seconds with B=100. Reference rows and alerts are loaded before timing. Reconstruction and the first score evaluation are included.','',
          table(pd.read_csv(OUT/'time_medians.csv'),dict(dataset='Dataset',model='Model',**{'1000':'1,000 rows','5000':'5,000 rows','10000':'10,000 rows'})),'']
    t=cards[(cards.stage=='E3-8')&(cards.label==1)&(cards.k==5)]
    if len(t):
        mean=t.groupby('method')[['overlap','fidelity','coverage','agreement']].mean().reset_index()
        rows.extend(['### Variation across independent summary halves','',
                     table(mean,dict(method='Selection',overlap='Feature-set overlap',fidelity='Fidelity',coverage='Mass',agreement='Top-5 agreement')),'',
                     'This table macro-averages attack summaries with equal weight for each dataset and detector. When a stable summary uses fewer than five fields, baseline budgets follow it. Undefined half-overlaps are excluded.',''])
    perf=trials[trials.stage=='E3-8'].groupby(['dataset','algorithm']).agg(f1=('f1','mean'),sd=('f1','std'),recall=('recall','mean'),fpr=('fpr','mean')).reset_index()
    if len(perf):
        rows.extend(['### Detection after training on one eighth','',table(perf,dict(dataset='Dataset',algorithm='Model',f1='Mean F1',sd='Seed SD',recall='Recall',fpr='FPR')),'',
          'If the detector changes its class, changes to its explanation can be expected. Card membership uses the frozen reference class. Retrained model fidelity uses the corresponding held-out score.',''])
    rows.extend(['## Verification record','',
        'Each three-model fit uses the same IDs, encoded columns and validation records. LR and SVM use 100 iterations and 0.01 regularization. GBT uses 50 depth-five trees with step size 0.1 and seed 42. Training is local Spark 3.5.5 on Java 17. Euclidean clustering, exact attribution, aggregation and the validation checks run on the driver. The fixed evaluation set is used once per run, with repeats paired by ID.','',
        'The exhaustive test uses six variable coordinates per fitted reference and 15 empirical donors, holding every other coordinate fixed. The six Shapley values are evaluated from all 64 coalitions, including independent masked-margin calculations. A separate audit checks every scorecard, record hashes, paired memberships and saved model parameters. The per-record additivity tolerance is 0.00001.','',
        '## Data sources','',
        '[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) · [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) · [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). The frozen input inventory lists each mirror URL and SHA-256 digest.',''])
    return chr(10).join(rows)

STYLE="""
:root{color-scheme:light;--ink:#162f40;--sea:#03645f;--line:#cbd6dc}
body{margin:0;background:#f7f8f6;color:var(--ink);font:16px/1.57 'Segoe UI',Arial,sans-serif}
main{max-width:1120px;margin:auto;padding:38px 5vw 88px;background:white}
h1{font-size:clamp(28px,4vw,48px);line-height:1.12;letter-spacing:-.04em;max-width:950px}
h2{margin:42px 0 12px;border-top:2px solid var(--sea);padding-top:15px;font-size:25px;line-height:1.26;letter-spacing:-.02em}
h3{color:var(--sea);margin:24px 0 10px}p{max-width:92ch}li{margin-bottom:.35em;overflow-wrap:anywhere}
a{color:var(--sea)}header{background:#14354a;color:white;padding:17px 5vw;display:flex;gap:22px;align-items:center;flex-wrap:wrap}
header a{color:white;text-decoration:none}header b{letter-spacing:.09em;margin-right:auto}
section{margin:20px 0;overflow:auto}
table{border-collapse:collapse;min-width:100%;font-variant-numeric:tabular-nums;font-size:14px;line-height:1.45}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{background:#e4f2f0;color:#174643;font-weight:650}
td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f6f9fb}
img{width:100%;height:auto;max-width:1060px;display:block;margin:auto}
#cards li{font-size:14px}small{color:#526579}
@media print{header{display:none}main{padding:0}body{font-size:10pt}table{font-size:8pt}td,th{padding:4px}section,figure,tr,img{break-inside:avoid}section{overflow:visible}h2,h3{break-after:avoid}#cards h2{break-before:page}thead{display:table-header-group}img{max-height:140mm;object-fit:contain}}
"""
def build(final):
    file=OUT/('REPORT.md' if final else 'PROGRESS.md')
    raw=file.read_text(encoding='utf8')
    if '## Evaluation sample and partition controls' not in raw:
        raw=raw.replace('## Literature',appendix()+chr(10)+'## Literature')

    file.write_text(raw,encoding='utf8')
    sections=[]
    for source in (raw,(OUT/'cards.md').read_text(encoding='utf8')):
        content=markdown.markdown(source,extensions=['tables','sane_lists'])
        content=content.replace('<table>','<section><table>').replace('</table>','</table></section>')
        content=content.replace('href="cards.md"','href="#cards"')
        def inline(match):
            path=OUT/match.group(1)
            data=base64.b64encode(path.read_bytes()).decode('ascii')
            return 'src="data:image/png;base64,'+data+'"'
        sections.append(re.sub('src="([^"]+[.]png)"',inline,content))
    brand='BD-21 · Spark MLlib' if final else 'BD-21 · Research in progress'
    nav='<header><b>'+brand+'</b><a href="#report">Results</a><a href="#cards">Class cards</a></header>'
    page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BD-21 · Explanation stability</title><style>'+STYLE+'</style><body>'+nav+'<main id="report">'+sections[0]+'<article id="cards">'+sections[1]+'</article></main></body></html>'
    dest=OUT/('BD-21.html' if final else 'progress.html')
    dest.write_text(page,encoding='utf8')
    print(dest,len(page),'characters')
if __name__=='__main__':
    import sys
    build('--final' in sys.argv)