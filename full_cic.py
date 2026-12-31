"""Freeze the Spark CIC fit and validation sides from the complete stratified split."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from mllib import ROOT

src=Path('data/cic')
dest=ROOT/'cic'
dest.mkdir(exist_ok=True,parents=True)
if (dest/'features.json').exists():
    raise RuntimeError('Existing frozen experiment, refusing to mix splits')
meta=json.loads((src/'manifest.json').read_text())
files=sorted(Path('data').glob('*orkingHours*.csv'))
assert len(files)==8
frames=[]
for file in files:
    with file.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==meta[file.name]
    frame=pd.read_csv(file,encoding='latin1',low_memory=False)
    frame.columns=frame.columns.str.strip()
    frame['label']=(frame.pop('Label').str.strip().str.upper()!='BENIGN').astype(int)
    assert set(meta['features']).issubset(frame.columns)
    frames.append(frame[meta['features']+['label']].astype('float32'))
rows=pd.concat(frames,ignore_index=True)
del frames
assert len(rows)==2830743
split=np.load(src/'official_split.npz')
train,held=split['train'],split['test']
fit,val=train_test_split(train,test_size=.2,stratify=rows.label.loc[train],random_state=42)
ids=np.load(src/'evaluation.npz')['ids']
assert np.isin(ids,held).all() and not np.intersect1d(fit,held).size
assert len(np.unique(np.concatenate([fit,val,held])))==len(rows)
features=rows[meta['features']].replace([np.inf,-np.inf],np.nan)
med=features.loc[fit].median().fillna(0)
scaler=StandardScaler()
for start in range(0,len(fit),50000):
    scaler.partial_fit(features.loc[fit[start:start+50000]].fillna(med).astype(float))
np.savez(dest/'scale.npz',mean=scaler.mean_,scale=scaler.scale_,median=med.to_numpy())
for name,indices in [('fit',fit),('val',val),('eval',ids)]:
    matrix=np.lib.format.open_memmap(dest/(name+'.npy'),mode='w+',dtype='float64',shape=(len(indices),len(med)))
    y=rows.label.loc[indices].to_numpy().astype(int)
    for i in range(0,len(indices),40000):
        block=indices[i:i+40000]
        x=scaler.transform(features.loc[block].fillna(med).astype(float))
        assert np.isfinite(x).all()
        matrix[i:i+len(block)]=x
        if name=='fit':
            with (dest/'features.csv').open('w' if i==0 else 'a') as stream:
                np.savetxt(stream,np.column_stack([block,y[i:i+len(block)],x]),fmt='%.17g',delimiter=',')
    np.savez(dest/(name+'.npz'),x=matrix,y=y,ids=indices)
    print(name,len(indices),y.sum(),flush=True)
    del matrix
(dest/'features.json').write_text(json.dumps(meta['features']))
