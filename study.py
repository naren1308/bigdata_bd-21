"""NSL-KDD pilot. Run from the repository root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits
from metrics import narrow,informative,overlap,boxes, matches, select_rules, stability, summarize, top

cfg = yaml.safe_load(Path('config.yaml').read_text())['study']


def read(split):
    path = Path('data',split+'.txt')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in Path('preprocess.py').read_text():
        raise ValueError(split)
    with path.open() as stream:
        rows = np.asarray(list(csv.reader(stream)))
    return rows[:,:41], (rows[:,41]!='normal').astype(int), digest


def encode(train,test):
    numeric = [0,*range(4,41)]
    scaler = StandardScaler().fit(train[:,numeric].astype(float))
    encoder = OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(train[:,1:4])
    names = ['x'+str(i) for i in numeric]+list(encoder.get_feature_names_out(['protocol','service','flag']))
    def transform(rows):
        return np.column_stack((scaler.transform(rows[:,numeric].astype(float)),encoder.transform(rows[:,1:4])))
    return transform(train),transform(test),names


def attribution(model,bg,x):
    if hasattr(model,'coef_'):
        values = (x-bg.mean(0))*model.coef_[0]
    else:
        from leaf_shap import prepare,explain
        if not hasattr(model,'paths'):
            model.paths=prepare(model,x)
        values,model.prepared=explain(model.paths,bg,x)
    error = abs(values.sum(1)+model.decision_function(bg).mean()-model.decision_function(x))
    if error.max()>1e-5:
        raise ValueError(error.max())
    return values


def evaluate(model,x,bg,phi,features):
    prediction = model.predict(x)
    scores = np.zeros(len(x))
    if hasattr(model,'coef_'):
        masked = np.broadcast_to(bg.mean(0),x.shape).copy()
        masked[:,features] = x[:,features]
        scores = model.decision_function(masked)
    else:
        from leaf_shap import masked_score
        scores = masked_score(model.prepared,features,model._raw_predict_init(bg[:1])[0,0],len(model.paths[0][2]))[model.alert_mask]
    mass = abs(phi).sum(1)
    return dict(fidelity=float(np.mean((scores>0)==prediction)),
                coverage=float(np.mean(abs(phi[:,features]).sum(1)/np.maximum(mass,1e-15))))


def experiment(models, backgrounds, x, validation, names, reference):
    values, rules, local = [], [], []
    lower,upper=validation.min(0),validation.max(0)
    for model,bg in zip(models,backgrounds):
        values.append(attribution(model,bg,x))
        candidates, indices = boxes(bg,model.predict(bg),x,cfg['clusters'],42)
        candidates=[narrow(r,lower,upper) for r in candidates]
        rules.append(candidates)
        local.append([informative(rule) for rule in (candidates[i] for i in indices)])
    ungrouped=np.array(values)
    grouped=list(dict.fromkeys(n.split('_')[0] for n in names))
    columns=[np.flatnonzero([n.split('_')[0]==g for n in names]) for g in grouped]
    values=np.stack([ungrouped[:,:,idx].sum(2) for idx in columns],axis=2)
    np.testing.assert_allclose(values.sum(2),ungrouped.sum(2),atol=1e-6)
    names=grouped
    cut = len(models)//2

    labels = reference.predict(x)
    cards = {}
    for label in (0,1):
        for model in models:
            model.alert_mask=labels==label
        subset = values[:cut,labels==label]
        if not subset.shape[1]:
            continue
        for k in (5,10):
            chosen, frequency, scores = summarize(subset,k)
            plain = top(abs(subset).mean((0,1)),len(chosen))
            random = np.random.default_rng(42).choice(len(names),len(chosen),replace=False)
            card = dict(direction=np.sign(subset.mean((0,1))[chosen]).tolist(),features=[names[i] for i in chosen], frequency=frequency, scores=scores)
            for method,features in [('stable',chosen),('mean',plain),('random',random)]:
                features=np.concatenate([columns[i] for i in features]).astype(int) if len(features) else []
                card[method] = [evaluate(m,x[labels==label],b,v[labels==label],features)
                                for m,b,v in zip(models[cut:],backgrounds[cut:],ungrouped[cut:])]
            cards[f'{label}-{k}'] = card
    selected = select_rules(rules[:cut],validation,reference.predict(validation))
    pred = np.full(len(x),-1)
    seen = np.zeros((2,len(x)),bool)
    for rule,_,_,_ in selected:
        mask = matches(rule,x)
        seen[rule[2]] |= mask
        pred[mask & (pred<0)] = rule[2]
    covered = pred>=0
    return dict(groups=names,cards=cards, pairs={str(k):stability(values,k) for k in (5,10)},
                rule_pairs=[float(np.mean([len(i&j)/max(1,len(i|j)) for i,j in zip(a,b)]))
                            for a,b in __import__('itertools').combinations(local,2)],
                rules=[[[float(v) if np.isfinite(v) else None for v in lo],[float(v) if np.isfinite(v) else None for v in hi],target,f,p,c] for (lo,hi,target),f,p,c in selected],
                coverage=float(covered.mean()), conflict=float(seen.all(0).mean()),
                fidelity=float(np.mean(pred[covered]==labels[covered])) if covered.any() else None)


def run(args):
    if args.dataset=='nsl':
        train,y,h1 = read('Train')
        test,z,h2 = read('Test')
        fit,val = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
        ids,_ = train_test_split(np.arange(len(z)),train_size=args.rows,stratify=z,random_state=42)
        # Use the identical training vocabulary for validation and test.
        data,combined,names = encode(train[fit],np.vstack([test[ids],train[val]]))
        points,validation = combined[:len(ids)],combined[len(ids):]
    else:
        root=Path('data',args.dataset)
        manifest=json.loads((root/'manifest.json').read_text())
        names=manifest['features']
        h1,h2=manifest['train'],manifest['test']
        training,valid,alerts=[np.load(root/(tag+'.npz')) for tag in ('train','validation','evaluation')]
        data,validation,points=[part['x'].astype(np.float64) for part in (training,valid,alerts)]
        fit,val,ids=training['ids'],valid['ids'],alerts['ids']
        y,z=training['y'],alerts['y']
        if args.rows!=len(ids):
            raise ValueError('Use frozen evaluation size')
    targets=y[fit] if args.dataset=='nsl' else y
    actual=z[ids] if args.dataset=='nsl' else z
    output = Path('results',args.dataset+'-'+args.model+'-grouped-'+str(args.runs))
    output.mkdir(parents=True,exist_ok=True)
    np.savez(output/'ids.npz',train=fit,validation=val,test=ids)
    def fit_model(index):
        model = {'lr':LogisticRegression(max_iter=200),'svm':LinearSVC(dual=False),
                 'gbt':GradientBoostingClassifier(n_estimators=50,max_depth=5,random_state=42)}[args.model]
        return model.fit(data[index],targets[index])
    ref = fit_model(slice(None))
    report = dict(hashes=[h1,h2],features=names,parameters=vars(args),
                  performance=classification_report(actual,ref.predict(points),output_dict=True))
    if (output/"report.json").exists():
        report=json.loads((output/"report.json").read_text())
        assert report["parameters"]==vars(args)
    seeds = range(42,42+args.runs)
    fixed = data[np.random.default_rng(42).choice(len(data),100,replace=False)]
    def save(stage,models,bgs):
        print(stage,flush=True)
        if stage in report: return
        report[stage] = experiment(models,bgs,points,validation,names,ref)
        pending=output/'report.pending'
        pending.write_text(json.dumps(report,indent=2,allow_nan=False))
        pending.replace(output/'report.json')
    save('E0',[ref]*2,[fixed]*2)
    if any(pair[0]!=1 for pair in report['E0']['pairs']['5']):
        raise ValueError('Fixed explanations diverged')
    for size in cfg['backgrounds']:
        save(f'E1-{size}',[ref]*args.runs,[data[np.random.default_rng(s).choice(len(data),size,replace=False)] for s in seeds])
    for count in cfg['counts']+([16] if args.dataset=='cic' else []):
        parts = [np.flatnonzero(np.fromiter((int.from_bytes(hashlib.blake2b(f'{s}:Train-{i}'.encode(),digest_size=8).digest(),'big')%count==0 for i in fit),bool)) for s in seeds]
        save(f'E2-{count}',[ref]*args.runs,[data[np.random.default_rng(s).choice(p,100,replace=False)] for s,p in zip(seeds,parts)])
        if f'E3-{count}' not in report:
            save(f'E3-{count}',[fit_model(p) for p in parts],[fixed]*args.runs)
        if f'size-{count}' not in report:
            samples=[np.random.default_rng(s).choice(len(data),len(data)//count,replace=False) for s in seeds]
            save(f'size-{count}',[fit_model(p) for p in samples],[fixed]*args.runs)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows',type=int,default=cfg['evaluation'])
    parser.add_argument('--runs',type=int,default=cfg['repeats'])
    parser.add_argument('--dataset',choices=['nsl','unsw','cic'],default='nsl')
    parser.add_argument('--model',choices=['lr','svm','gbt'],default='lr')
    with threadpool_limits(1):
        run(parser.parse_args())


