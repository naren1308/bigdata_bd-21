"""Validate experiment reports and render a table from completed conditions only."""
import csv,json
from pathlib import Path
from statistics import mean
import numpy as np
from sklearn.metrics import confusion_matrix
from itertools import product

root=Path('results')
out=Path('MEASUREMENTS.md')
lines=['# BD-21 measurements','','## Spark full-training control on NSL-KDD','',
       'The same 10,000 held-out rows are compared across 2, 4 and 8 partitions. Prediction changes use 2 as the reference. Explanation similarity averages all three pairs after grouping one-hot columns.','',
       '| Model | Accuracy 2 / 4 / 8 | Changed predictions 4 / 8 | Jaccard 5 | Jaccard 10 |',
       '|---|---|---|---:|---:|']
summary=json.loads((root/'E4/comparison.json').read_text())
for model in ['lr','svm','gbt']:
    section=summary[model]
    scores=[np.load(root/'E4'/f'{model}-{k}.npy') for k in (2,4,8)]
    assert all(s.shape==(10000,) and np.isfinite(s).all() for s in scores)
    flips=[int(((v>0)!=(scores[0]>0)).sum()) for v in scores[1:]]
    accuracy=' / '.join(f'{item[0]:.2%}' for item in section['metrics'])
    five,ten=[mean(row[0] for row in section['pairs'][str(k)]) for k in [5,10]]
    lines.append(f'| {model.upper()} | {accuracy} | {flips[0]} / {flips[1]} | {five:.3f} | {ten:.3f} |')
lines+=['','## Local paired experiments','','Each completed condition uses the same 10,000 evaluation rows. E0 has one repeat pair. Other conditions have 45 pairs from ten seeds. These pairs share runs. Their spread describes variation and is unsuitable for independent-sample inference.','',
        'E1 draws a background of the indicated size. E2 draws 100 rows from hash bucket zero. E3 trains on that bucket with a frozen background. The size control samples an equally sized fraction without partitioning. The suffix is K for E2, E3 and size.','',
        '| Dataset | Model | Completed conditions | Accuracy | Attack recall |','|---|---|---:|---:|---:|']
table=[]
for ds,model in product(['nsl','unsw','cic'],['lr','svm','gbt']):
    folder=root/f'{ds}-{model}-grouped-10'
    file=folder/'report.json'
    total=17 if ds=='cic' else 14
    if not file.exists():
        lines.append(f'| {ds} | {model} | 0/{total} | — | — |')
        continue
    report=json.loads(file.read_text())
    ids=np.load(folder/'ids.npz')
    assert len(np.unique(ids['test']))==10000
    assert not np.intersect1d(ids['train'],ids['validation']).size
    if ds=='cic':
        assert not np.intersect1d(ids['train'],ids['test']).size
    for key,row in report.items():
        if 'pairs' not in row:continue
        assert len(row['pairs']['5'])==(1 if key=='E0' else 45)
        if key=='E0':assert row['pairs']['5'][0][0]==row['pairs']['10'][0][0]==1
        result=dict(dataset=ds,model=model,stage=key)
        for k in ['5','10']:
            pairs=np.asarray(row['pairs'][k],dtype=float)
            assert np.isfinite(pairs[:,0]).all()
            result['jaccard'+k]=pairs[:,0].mean()
            result['sd'+k]=pairs[:,0].std()
            result['tau'+k]=np.nanmean(pairs[:,1])
        for field in ['coverage','conflict','fidelity']:
            result[field]=row[field]
        result['rule_overlap']=mean(row['rule_pairs'])
        card=row['cards'].get('1-5',{})
        for method in ('stable','mean','random'):
            if method in card:
                result[method]=mean(v['fidelity'] for v in card[method])
        table.append(result)
    count=sum(r['dataset']==ds and r['model']==model for r in table)
    perf=report['performance']
    lines.append(f"| {ds} | {model} | {count}/{total} | {perf['accuracy']:.2%} | {perf.get('1',perf.get('1.0'))['recall']:.2%} |")
with (root/'measurements.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in table for k in row)))
    writer.writeheader()
    writer.writerows(table)
lines+=['','The CSV gives pairwise mean Jaccard, population standard deviation, Kendall tau-b on the first run’s top 20, rule coverage, conflict and agreement on covered rows. The final three columns give held-out fidelity for the predicted attack class at budget five.','',
        'The local runs use scikit-learn, a fixed four-cluster box approximation, a five-seed discovery set and five evaluation seeds. Rule overlap describes feature sets only. Within each run the same background supplies both cluster training rows and SHAP reference rows.']
out.write_text(chr(10).join(lines),encoding='utf-8')
print(len(table),'validated conditions')

