"""Build deterministic numeric splits from the two CSV corpora."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import train_test_split

def prepare(name):
    out=Path('data',name)
    out.mkdir(exist_ok=True)
    if name=='unsw':
        files=[Path('data',s+'.csv') for s in ('test','train')]
        train,test=[pd.read_csv(path) for path in files]
        # This mirror names the 175341-row file test.csv.
        assert (len(train),len(test))==(175341,82332)
        categories=['proto','service','state']
        for frame in [train,test]:
            frame.drop(columns=['id','attack_cat'],inplace=True)
    else:
        files=sorted(Path('data').glob('*orkingHours*.csv'))
        if len(files)!=8:
            raise ValueError('Expected eight CIC-IDS2017 files')
        frames=[]
        for file in files:
            frame=pd.read_csv(file,encoding='latin1',low_memory=False)
            frame.columns=frame.columns.str.strip()
            frame=frame.drop(columns=['Flow ID','Source IP','Destination IP','Source Port','Timestamp','Fwd Header Length.1'],errors='ignore')
            frame['label']=(frame.pop('Label').str.strip().str.upper()!='BENIGN').astype(int)
            if not frame.columns.is_unique:
                raise ValueError(file)
            frames.append(frame.astype('float32'))
        all_rows=pd.concat(frames,ignore_index=True)
        del frames
        if len(all_rows)!=2830743:
            raise ValueError(len(all_rows))
        train_ids,test_ids=train_test_split(all_rows.index,test_size=.3,stratify=all_rows.label,random_state=42)
        np.savez(out/'official_split.npz',train=train_ids,test=test_ids)
        sample,_=train_test_split(train_ids,train_size=100000,stratify=all_rows.label.loc[train_ids],random_state=42)
        train=all_rows.loc[sample]
        test=all_rows.loc[test_ids]
        del all_rows
        categories=[]
    manifest={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files}
    fit,val=train_test_split(train,test_size=.2,stratify=train.label,random_state=42)
    points,_=train_test_split(test,train_size=10000,stratify=test.label,random_state=42)
    numeric=[c for c in train if c not in categories+['label']]
    def clean(frame):
        return frame[numeric].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    medians=clean(fit).median().fillna(0)
    scaler=StandardScaler().fit(clean(fit).fillna(medians))
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(fit[categories]) if categories else None
    names=numeric+(list(encoder.get_feature_names_out()) if encoder else [])
    for tag,frame in [('train',fit),('validation',val),('test',test)]:
        raw=clean(frame).fillna(medians)
        raw['label']=frame.label
        raw['record_id']=frame.index
        raw[categories]=frame[categories]
        raw.to_parquet(out/(tag+'.parquet'),index=False)
        manifest[tag]=[len(frame),int(frame.label.sum())]
    for tag,frame in [('train',fit),('validation',val),('evaluation',points)]:
        x=scaler.transform(clean(frame).fillna(medians))
        if encoder:
            x=np.column_stack([x,encoder.transform(frame[categories])])
        assert np.isfinite(x).all()
        np.savez(out/(tag+'.npz'),x=x,y=frame.label.to_numpy(),ids=frame.index.to_numpy())
    manifest['features']=names
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(name,manifest['train'],manifest['test'])

if __name__=='__main__':
    import sys
    prepare(sys.argv[1])
