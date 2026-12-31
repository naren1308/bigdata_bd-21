"""Validate paired reports, create class cards and compare fixed-row stability."""
from pathlib import Path
from statistics import mean
from itertools import product
import hashlib,json,sys
import numpy as np
import pandas as pd

def render(strict):
    destination=Path('results')
    for dataset in ('unsw','cic'):
        folder=Path('data',dataset)
        metadata=json.loads((folder/'manifest.json').read_text())
        for filename,digest in metadata.items():
            if filename.endswith('.csv'):
                with open(Path('data',filename),'rb') as stream:
                    assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,filename
        for split in ('train','validation','test'):
            y=pd.read_parquet(folder/(split+'.parquet'),columns=['label','record_id'])
            assert [len(y),int(y.label.sum())]==metadata[split]
            assert y.record_id.is_unique
        if dataset=='cic':
            split=np.load(folder/'official_split.npz')
            assert len(np.union1d(split['train'],split['test']))==2830743
            assert not np.intersect1d(split['train'],split['test']).size
    lines=['# Class summaries','',
           'K = 8, bucket zero, fixed reference background. Arrows give the mean change in the attack margin. Percentages next to features give selection frequency. Each summary uses the first five seeds and is evaluated on the other five.','']
    rows=[]
    for dataset in ('nsl','unsw','cic'):
        frozen=None
        for model in ('lr','svm','gbt'):
            folder=destination/f'{dataset}-{model}-grouped-10'
            if not (folder/'report.json').exists():
                if strict:raise ValueError(folder)
                continue
            ids=np.load(folder/'ids.npz')
            if frozen is None:frozen=ids
            for part in ['train','test','validation']:
                np.testing.assert_array_equal(ids[part],frozen[part])
            report=json.loads((folder/'report.json').read_text())
            expected=['E0','E1-50','E1-100','E1-500','E1-1000']
            for k in ([2,4,8,16] if dataset=='cic' else [2,4,8]):
                expected.extend([f'E2-{k}',f'E3-{k}',f'size-{k}'])
            if strict:
                assert all(stage in report for stage in expected),folder
            for stage in expected:
                if stage not in report:continue
                row=report[stage]
                for k in ['5','10']:
                    pairs=np.asarray(row['pairs'][k],float)
                    assert pairs.shape==((1 if stage=='E0' else 45),2)
                    assert np.isfinite(pairs).all()
                    assert ((pairs[:,0]>=0)&(pairs[:,0]<=1)).all()
                    assert (abs(pairs[:,1])<=1.000001).all()
                    if stage=='E0':np.testing.assert_allclose(pairs,1)
                assert 0<=row['conflict']<=row['coverage']<=1
                for key,card in row['cards'].items():
                    for method in ['stable','mean','random']:
                        assert len(card[method])==(1 if stage=='E0' else 5)
                        for result in card[method]:
                            assert all(0<=result[k]<=1.000001 for k in ['fidelity','coverage'])
                rows.append((dataset,model,stage))
            if 'E3-8' not in report:continue
            row=report['E3-8']
            lines.extend([f'## {dataset.upper()} · {model.upper()}',''])
            for label,target in [(0,'Normal'),(1,'Attack')]:
                card=row['cards'][f'{label}-5']
                ranked=[]
                for name,sign in zip(card['features'],card['direction']):
                    freq=card['frequency'][row['groups'].index(name)]
                    ranked.append(f"{name} {('↑' if sign>0 else '↓' if sign<0 else '≈')} ({freq:.0%})")
                lines.extend([f"**{target}**  "+', '.join(ranked),''])
                for method in ['stable','mean','random']:
                    score=mean(v['fidelity'] for v in card[method])
                    coverage=mean(v['coverage'] for v in card[method])
                    lines.extend([f'- {method.capitalize()} selection gives {score:.1%} agreement and {coverage:.1%} attribution coverage.',''])
                for lo,hi,cls,frequency,precision,gain in row['rules']:
                    if cls!=label:continue
                    terms=[f'{a:.3g} ≤ {feature} ≤ {b:.3g}' for feature,a,b in zip(report['features'],lo,hi) if a is not None]
                    lines.extend([f'- Box observed in {frequency:.0%} of discovery runs, validation agreement {precision:.1%}, new coverage {gain:.1%}. '+', '.join(terms),''])
    Path('CARDS.md').write_text(chr(10).join(lines),encoding='utf8')
    print(len(rows),'conditions passed split, pair and summary checks')
    if strict:assert len(rows)==135

if __name__=='__main__':
    render('--strict' in sys.argv)
