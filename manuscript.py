"""Render reproducible results and per-class cards, with an explicit completeness gate."""
from pathlib import Path
from itertools import product
import json,sys,hashlib
import pandas as pd
import numpy as np
from publication import compile_tables,figure,NAMES,MODELS,OUT
from mllib import ROOT
from spark_study import atomic

NSL=('duration protocol service flag src_bytes dst_bytes land wrong_fragment urgent hot num_failed_logins logged_in '
     'num_compromised root_shell su_attempted num_root num_file_creations num_shells num_access_files num_outbound_cmds '
     'is_host_login is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate '
     'diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate dst_host_diff_srv_rate '
     'dst_host_same_src_port_rate dst_host_srv_diff_host_rate dst_host_serror_rate dst_host_srv_serror_rate '
     'dst_host_rerror_rate dst_host_srv_rerror_rate').split()
def clean(s):
    return NSL[int(s[1:])] if s.startswith('x') and s[1:].isdigit() else s

def show(value):
    if isinstance(value,(int,np.integer)):return str(value)
    if isinstance(value,(float,np.floating)):return f'{value:.3f}' if np.isfinite(value) else '—'
    return str(value).replace('|','/')

def table(df,mapping):
    rows=['| '+' | '.join(mapping.values())+' |','|'+'---|'*len(mapping)]
    rows+=['| '+' | '.join(map(show,row))+' |' for row in df[list(mapping)].itertuples(index=False,name=None)]
    return chr(10).join(rows)

def make_cards():
    details=['# BD-21 analyst cards','',
        'The conditions below use eight training buckets. Positive contributions raise the attack margin. The rules describe model behaviour in transformed coordinates. A matching box does not establish an attack.','']
    quality=[]
    for ds,kind in product(NAMES,MODELS):
        root=ROOT/ds
        file=root/'paired'/kind/'E3-8.json'
        diag=root/(kind+'-castle.json')
        if diag.exists():
            q=json.loads(diag.read_text())
            quality.append(dict(dataset=NAMES[ds],algorithm=kind.upper(),**{k:v for k,v in q.items() if k!='rules'}))
        if not file.exists():continue
        row=json.loads(file.read_text())
        schema=json.loads((root/'schema.json').read_text())
        details.extend([f"## {NAMES[ds]} · {MODELS[kind]}",''])
        for label,title in [(0,'Normal'),(1,'Attack')]:
            card=row['cards'].get(f'{label}-5')
            details.extend([f'### {title}',''])
            if not card:
                details.extend(['The reference model assigned no evaluation rows to this class.',''])
                continue
            marked=set()
            for rule in row['rules']:
                if rule['label']==label:
                    marked.update(schema['columns'][int(n)].split('_')[0] for n in rule['conditions'])
            features=card['stable']['features']
            for name,direction in zip(features,card['direction']):
                j=schema['groups'].index(name)
                symbol='↑' if direction>0 else '↓' if direction<0 else '≈'
                both=' · also in a box' if name in marked else ''
                details.append(f"- **{clean(name)}** {symbol} · selected in {card['selection'][j]:.0%} of discovery runs{both}")
            if not features:details.append('No feature met the selection threshold.')
            details.append('')
            for entry in row['rules']:
                if entry['label']!=label:continue
                terms=[f'{low:.4g} ≤ {clean(schema["columns"][int(col)])} ≤ {high:.4g}' for col,(low,high) in entry['conditions'].items()]
                details.extend([f"- Discovery frequency {entry['frequency']:.0%}, validation precision {entry['precision']:.1%}, new coverage {entry['new_coverage']:.1%}. "+', '.join(terms)+'.',''])
            stats=card['stable']['heldout']
            details.extend([f"Mean held-out fidelity {np.mean([s['fidelity'] for s in stats]):.1%}. Mean absolute attribution captured {np.mean([s['coverage'] for s in stats]):.1%}.",''])
    pd.DataFrame(quality).to_csv(OUT/'castle.csv',index=False)
    (OUT/'cards.md').write_text(chr(10).join(details),encoding='utf8')

def publish(final):
    data,summary,freq=compile_tables()
    if final:
        from audit_mllib import validate
        validate(True)
        assert len(data)==138
    figure(data,summary,freq)
    make_cards()
    performance=pd.read_csv(OUT/'detection.csv')
    rules=pd.read_csv(OUT/'castle.csv')
    pct=lambda col:float(np.mean(col))*100
    lines=['# BD-21 · Explanation stability and global summaries across partitions','',
           'Final evaluation' if final else 'Interim evaluation. Only finished Spark measurements appear below.','',
           '## Research question','',
           'When a supervised intrusion detector sees a different partition of training data, how much do the reasons for the same alert change? We separate input layout, background sampling, local fitting and optimization effects. Abstract scores refer to the attack decision margin.','',
           '## Detection quality','',
           table(performance,dict(dataset='Dataset',algorithm='MLlib',accuracy='Accuracy',precision='Precision',recall='Recall',f1='F1',roc_auc='ROC AUC',average_precision='AP',fpr='FPR')),'',
           'Recall measures attacks detected. FPR measures benign flows incorrectly sent for investigation. The same 10,000 stratified test records supply metrics within a dataset. Average precision (AP) is the stepwise precision-recall area.','']
    base=data[data.stage=='E0']
    if not base.empty:
        best=performance.loc[performance.f1.idxmax()]
        high=performance.loc[performance.fpr.idxmax()]
        lines.extend([f"The highest reference F1 was {best.f1:.3f} for {best.dataset} {best.algorithm}. The largest benign false-positive rate was {high.fpr:.1%} for {high.dataset} {high.algorithm}. Both depend on the split and class distribution.",''])
    lines.extend(['## Background and training effects','',
        'For each reference detector we froze the inputs and background in E0. E1 resampled the background. E2 sampled the same number of background rows from one random bucket. E3 retrained the detector on a single bucket with the original background. The size control drew an equally sized fraction without hashing. Fewer rows and the identity of selected records both vary when the bucket count increases.',''])
    ref=data[data.stage=='E1-100'].set_index(['dataset','algorithm'])
    final_rows=[]
    for ds,name in NAMES.items():
        for kind in MODELS:
            part=data[(data.dataset==name)&(data.algorithm==kind.upper())].set_index('stage')
            for k in [2,4,8]+([16] if ds=='cic' else []):
                keys=['E1-100',f'E2-{k}',f'E3-{k}',f'size-{k}']
                if not all(key in part.index for key in keys):continue
                noise,background,local,control=[part.loc[key] for key in keys]
                final_rows.append(dict(dataset=name,model=kind.upper(),K=k,E1=noise.j5,E2=background.j5,E3=local.j5,control=control.j5,
                                      change=local.j5-noise.j5,rule=local.rule_stability,tau=local.tau5,sd=local.sd5,j10=local.j10))
    if final_rows:
        matrix=pd.DataFrame(final_rows)
        matrix.to_csv(OUT/'contrasts.csv',index=False)
        lines.extend([table(matrix,dict(dataset='Dataset',model='Model',K='K',E1='E1',E2='E2',E3='E3',control='Size',change='E3 − E1',sd='E3 SD',j10='J10',tau='Tau-b',rule='Rule')),''])
        pivot=matrix[matrix.K==8]
        if len(pivot):
            worst=pivot.loc[pivot.change.idxmin()]
            lines.extend([f"At K=8, {int((pivot.change<0).sum())} of {len(pivot)} comparisons had lower mean top-five Jaccard after local training than after background sampling alone. The smallest difference was {worst.change:+.3f} for {worst.dataset} {worst.model}. The median absolute gap between E2 and E1 was {abs(pivot.E2-pivot.E1).median():.3f}. The equivalent gap between E3 and the size control was {abs(pivot.E3-pivot.control).median():.3f}.",''])
    lines.extend(['J5 and J10 use intersection over union of each record’s top features after summing signed dummy contributions by field. Tau-b ranks absolute contributions on the first run’s 20 highest-importance features. Each comparison averages the fixed records, then all unordered run pairs. The SD describes pair dispersion. Pairs share seeds, so treating them as independent replicates would understate uncertainty. Rule stability averages active-feature Jaccard and mean interval intersection over union. Label agreement is reported separately.','',
        '![Background variation](E1-j5.png)','','![Partition variation](E3-j5.png)','','![Sampling and local fits](j5-bars.png)','','![Rule and feature stability](rule_stability-bars.png)','','![Box stability](E3-rule_stability.png)','','## Do stable cards preserve decisions?','',
        'We split seeds into two consecutive groups of five. The first group discovers features using median normalized importance × selection frequency × per-record sign agreement. A feature needs at least three selections. We compare the result with equally sized mean-absolute and random selections. Each held-out model keeps the selected fields and averages the masked margin over its own reference rows. Coverage is the share of absolute grouped attribution retained. Analyst agreement counts overlap with each record’s own top k. This is an analyst proxy.',''])
    comparison=summary[(summary.stage=='E3-8')&(summary.label==1)&(summary.k==5)]
    if not comparison.empty:
        lines.extend([table(comparison,dict(dataset='Dataset',algorithm='Model',method='Method',budget='Fields',overlap='Half Jaccard',fidelity='Fidelity',coverage='Coverage',agreement='Analyst agreement')),''])
        paired=comparison.pivot(index=['dataset','algorithm'],columns='method',values='fidelity').dropna()
        if len(paired):
            delta=paired.stable-paired.plain
            lines.extend([f'Stability weighting improved attack-card fidelity in {int((delta>1e-10).sum())} of {len(delta)} comparisons. The median change was {delta.median():+.3f}. A blank half-overlap means there was no defined union.',''])
    lines.extend(['![Held-out fidelity](fidelity-bars.png)','','[Class cards, conditions, vote frequency and overlap](cards.md)','','## CASTLE verification','',
        'MLlib predictions label each background. We select one cluster count per dataset by the largest normalized distance below the chord of the inertia curve from 2 through 40, using 3,000 training rows. Each cluster gets a majority label, a centroid and coordinate bounds. Every observation uses its nearest centroid. The global summariser drops conditions spanning at least 95% of the fit range, matches same-label boxes at 0.7 similarity and uses median bounds. Validation precision, frequency and incremental coverage rank up to five rules per label. Highest precision resolves conflicts. Coverage and agreement on covered records answer different questions.','',
        'We checked raw boxes separately from compressed rules. For the optional local stage, each of 100 probes receives 128 neighbours formed by interpolation with training donors. A weighted ridge fit uses inverse-one-plus-distance to every centroid. Interpolation can produce fractional indicator values. Pivot agreement measures the local fit at the probe, with no claim of causal meaning.',''])
    if len(rules):lines.extend([table(rules,dict(dataset='Dataset',algorithm='Model',k='Pivots',purity='Purity',coverage='Box coverage',cross_class_iou='IoU',quality='Q',nearest_agreement='Nearest fidelity',local_agreement='Surrogate fidelity')),''])
    local=data[data.stage=='E3-8']
    if len(local):
        lines.extend([table(local,dict(dataset='Dataset',algorithm='Model',rule_jaccard='Feature J',interval='Interval IoU',same_label='Same label',rule_coverage='Covered',rule_fidelity='Covered fidelity',conflict='Conflict')),''])
    lines.extend(['## Computation and reproducibility','',
       'Each empirical background has 50, 100, 500 or 1,000 actual training records. The exact linear margin attribution multiplies each coefficient by its departure from the background mean. For trees, each weighted Spark leaf is an indicator of split constraints. We enumerate the joint split pass patterns of the row and the empirical background. Shapley weights allocate the leaf value over features on which the two patterns differ, accounting for repeated splits. We check reconstruction before grouping and after grouping. No probability transformation enters the SHAP game.','',
       '![Measured runtime](E1-median_seconds.png)','','The timing table gives explanation-only medians for ten seeds after loading the matrices. E0 provides the two-repeat check and E4 has three fits. Timings include CPU contention from concurrent local runs. They describe this computer.','',
       '[Measured runtimes and detection by seed](trials.csv) · [All paired stability measurements](stability.csv) · [Held-out summary comparisons](summaries.csv) · [Feature frequencies](selection.csv)',''])
    for ds in NAMES.values():
        if (OUT/(ds+'-frequency.png')).exists():lines.extend([f'![{ds} feature frequency]({ds}-frequency.png)',''])
    lines.extend(['## Scope and limitations','',
        'The public datasets use different traffic sources. A random CIC split can share repeated flows and collection-day artefacts across splits. Accuracy alone cannot show generalization to new campaigns. The two-class target merges different attack families. MLlib runs locally with Spark training and NumPy explanation on the driver. Sparse zero contributions can create tied rankings. The first-run rank reference and fixed tie order matter. The E3 experiment follows one hash bucket across ten different seeds. Only E4 changes Spark partition count while retaining the whole fit split.','',
        'The rule implementation follows the workflow definition of CASTLE. It uses a finite training background and explicit settings for cluster selection, neighbourhood sampling and surrogate regularization. The original authors’ exact software and the other team’s run manifest were unavailable.','',
        '## Literature','',
        'The base study explains Spark-based PSO clustering. Here we compare explanations for supervised intrusion classifiers across partition layouts, training subsets and resampled backgrounds. [Base study, 2024](https://journals.agh.edu.pl/csci/article/view/5891).','',
        'The CASTLE paper describes clustering, rule boxes, pivot proximity and surrogate regression. Our implementation follows these steps and documents the user-defined neighbourhood. [Published CASTLE methodology](https://link.springer.com/article/10.1007/s12559-024-10272-6).',''])
    (OUT/('REPORT.md' if final else 'PROGRESS.md')).write_text(chr(10).join(lines),encoding='utf8')
    print(len(data),'conditions rendered')
if __name__=='__main__':publish('--final' in sys.argv)