"""Measure repeated input vectors and write types, counts, and split hashes without publishing traffic."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from audit_mllib import digest
from mllib import ROOT
from publication import OUT,NAMES

def fingerprints(rows):
    for row in rows:
        # Treat signed zero identically because the training algorithms do.
        yield hashlib.blake2b(np.where(row==0,0.,row).astype('<f8').tobytes(),digest_size=16).digest()

def freeze():
    meta={}
    rows=[]
    for ds,display in NAMES.items():
        folder=ROOT/ds
        entry={}
        source=np.load(folder/'fit.npz')
        fit=np.load(folder/'fit.npy',mmap_mode='r') if (folder/'fit.npy').exists() else source['x']
        evaluation=np.load(folder/'eval.npz')['x']
        alerts=list(fingerprints(evaluation))
        look=set(alerts)
        train_matches=set(code for code in fingerprints(fit) if code in look)
        for tag in ['fit','val','eval']:
            file=folder/(tag+'.npz')
            part=np.load(file)
            ids=part['ids']
            labels=part['y']
            assert len(ids)==len(labels)==len(np.unique(ids))
            assert set(labels)=={0,1}
            entry[tag]=dict(rows=len(ids),attack=int(sum(labels)),sha256=digest(file),
                        records=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
        entry['evaluation_train_repeats']=sum(h in train_matches for h in alerts)
        entry['unique_vectors']=len(look)
        entry['fit_width']=fit.shape[1]
        entry['columns']=json.loads((folder/'features.json').read_text())
        assert len(entry['columns'])==entry['fit_width']
        assert len(set(entry['columns']))==entry['fit_width']
        meta[display]=entry
        rows.append(dict(dataset=display,fit=entry['fit']['rows'],validation=entry['val']['rows'],
                         evaluation=entry['eval']['rows'],alerts=entry['eval']['attack'],width=entry['fit_width'],
                         unique_vectors=len(look),seen_feature_vectors=entry['evaluation_train_repeats']))
        print(display,rows[-1],flush=True)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'samples.csv',index=False)
    (OUT/'splits.json').write_text(json.dumps(meta,indent=2))
    (OUT/'inputs.json').write_text(Path('sources.json').read_text())
if __name__=='__main__':freeze()
