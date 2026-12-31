"""Release gate: require complete result matrices, paired controls, and checksums."""
from pathlib import Path
import json,hashlib
from itertools import product
import numpy as np
import pandas as pd
from mllib import ROOT,CONFIG,SEEDS,counts
from spark_study import conditions
from publication import OUT,NAMES,MODELS
from audit_mllib import digest

def check():
    manifest=ROOT/'verified.json'
    report=json.loads(manifest.read_text())
    assert report['totals']==dict(explanations=12870000,fits=615,conditions=138,replicates=96),report['totals']
    stability=pd.read_csv(OUT/'stability.csv')
    trials=pd.read_csv(OUT/'trials.csv')
    cards=pd.read_csv(OUT/'summaries.csv')
    classification=pd.read_csv(OUT/'detection.csv')
    assert len(classification)==9 and len(stability)==138 and len(trials)==1287
    assert len(pd.read_csv(OUT/'contrasts.csv'))==30
    assert len(pd.read_csv(OUT/'castle.csv'))==9
    assert len(pd.read_csv(OUT/'time_by_rows.csv'))==81
    assert len(cards.drop_duplicates(['dataset','algorithm','stage','label','k','method']))==len(cards)
    assert np.isfinite(trials.select_dtypes('number').values).all()
    for ds,model in product(NAMES,MODELS):
        path=ROOT/ds
        assert (path/(model+'-pivots.json')).exists()
        profile=json.loads((path/(model+'-pivots.json')).read_text())
        assert len(profile['local']['weights'])==100
        assert 2<=len(profile['centers'])<=40
        for stage,tags,b in conditions(ds):
            f=path/'paired'/model/(stage+'.json')
            trial=json.loads(f.read_text())
            if stage.startswith(('E1','E2')):
                actual=[c['background'] for c in trial['trials']]
                assert len(set(map(tuple,actual)))==10
            if stage.startswith(('E3','size')):
                bg=set(tuple(c['background']) for c in trial['trials'])
                assert len(bg)==1
            for item in trial['rule_validation']:
                assert 0<=item['coverage']<=1
            assert trial['rows']==10000
            if stage=='E0':
                assert min(trial['rule_pairs'][0][2:])>=1-1e-12
        assert (path/'ref'/(model+'.json')).is_file()
    e0=json.loads(Path('results/E4/repartition.json').read_text())
    assert set(e0)=={'2','4','8'} and all(v==0 for row in e0.values() for v in row.values())
    for plot in OUT.glob('*.png'):
        from PIL import Image
        with Image.open(plot) as im:
            assert im.width>500 and im.height>300
            im.verify()
    assert (OUT/'REPORT.md').stat().st_size>3000
    assert (OUT/'cards.md').read_text(encoding='utf8').count('### Attack')==9
    assert (OUT/'cards.md').read_text(encoding='utf8').count('### Normal')==9
    saved={item.as_posix():digest(item) for item in [*OUT.glob('*.csv'),*OUT.glob('*.png'),*OUT.glob('*.md')] if item.name != 'PROGRESS.md'}
    (OUT/'SHA256.json').write_text(json.dumps(saved,indent=2))
    print('Release gate passed',len(saved),'files')
if __name__=='__main__':check()

