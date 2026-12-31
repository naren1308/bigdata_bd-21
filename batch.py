"""Run a reproducible batch and fail on missing stages."""
import sys,subprocess,json,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def task(item):
    name,model=item.split('-')
    log=Path(item+'.progress')
    with log.open('w') as stream:
        subprocess.run([sys.executable,'-u','study.py','--dataset',name,'--model',model,'--runs','10','--rows','10000'],stdout=stream,stderr=subprocess.STDOUT,check=True)
    folder=Path('results',item+'-grouped-10')
    report=json.loads((folder/'report.json').read_text())
    for count in [2,4,8]+([16] if name=='cic' else []):
        for stage in ['E2','E3','size']:
            assert len(report[f'{stage}-{count}']['pairs']['5'])==45
    print('complete',item,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        futures=[pool.submit(task,item) for item in sys.argv[2:]]
        for job in futures:
            job.result()
