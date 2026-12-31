"""Reproduce the local Spark experiment from immutable input hashes."""
import os
from pathlib import Path
import subprocess,sys,json
import argparse
import shutil
from datetime import datetime,timezone

BASE=Path(__file__).resolve().parent
os.chdir(BASE)
if not os.getenv('JAVA_HOME'):
    import jdk4py
    os.environ['JAVA_HOME']=str(jdk4py.JAVA_HOME)
os.environ.update(SPARK_LOCAL_IP='127.0.0.1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
if os.name=='nt':
    Path('results/tmp').mkdir(exist_ok=True,parents=True)
    os.environ.update(TEMP='results/tmp',TMP='results/tmp')

def invoke(script,*args):
    print(datetime.now(timezone.utc).isoformat(),script,*args,flush=True)
    subprocess.run([sys.executable,'-u',script+'.py',*args],check=True)

def prepare():
    invoke('fetch_data')
    for ds in ['unsw','cic']:
        src=Path('data',ds)
        if not (src/'manifest.json').exists():invoke('datasets',ds)
    if not Path('results/E4/split.npz').exists():invoke('spark_control')
    invoke('compare_spark')
    invoke('repartition')
    if not Path('results/mllib/cic/features.json').exists():invoke('full_cic')
    from mllib import freeze,ROOT
    for ds in ['nsl','unsw','cic']:
        if not (ROOT/ds/'features.json').exists():freeze(ds)
        if ds=='cic':
            import numpy as np
            assert len(np.load(ROOT/ds/'fit.npz')['ids'])==1585216

def score():
    invoke('spark_study')
    invoke('split_summary')
    invoke('castle_check')

def publish():
    invoke('verify_spark')
    invoke('verify_study')
    invoke('audit_mllib','--strict')
    invoke('benchmark_shap')
    invoke('split_check')
    invoke('manuscript','--final')
    invoke('findings')
    invoke('offline','--final')
    invoke('release_check')
    invoke('package_results')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['all','inputs','train','explain','draft','release','check'])
    opt=parser.parse_args()
    if opt.step in ['inputs','all']:prepare()
    if opt.step in ['train','all']:invoke('mllib','nsl','unsw','cic')
    if opt.step in ['explain','all']:score()
    if opt.step in ['release','all']:publish()
    if opt.step=='draft':
        invoke('audit_mllib')
        invoke('manuscript')
    if opt.step=='check':
        invoke('verify_spark')
        invoke('verify_study')
        invoke('audit_mllib')

