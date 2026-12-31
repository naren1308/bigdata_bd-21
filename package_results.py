"""Package human-readable results and a compact, verifiable model exchange."""
from pathlib import Path
import shutil,json,hashlib,zipfile
from audit_mllib import digest
from mllib import ROOT
from publication import OUT,NAMES,MODELS

def package():
    snapshot=OUT/'handoff'
    snapshot.mkdir(exist_ok=True)
    copy=[Path('config.yaml'),Path('sources.json'),Path('environment-study.txt'),Path('RUNS.md'),Path('requirements.txt')]
    for ds in NAMES:
        field=ROOT/ds
        copy.extend([field/'features.json',field/'schema.json'])
        for kind in MODELS:
            copy.extend([field/'ref'/(kind+'.json'),field/(kind+'-pivots.json')])
        dst=snapshot/ds
        dst.mkdir(exist_ok=True)
        import numpy as np
        for name in ['fit','val','eval']:
            block=np.load(field/(name+'.npz'))
            np.save(dst/(name+'-ids.npy'),block['ids'])
    copy.append(ROOT/'verified.json')
    for file in copy:
        target=snapshot/file
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(file,target)
    checks={p.relative_to(snapshot).as_posix():digest(p) for p in snapshot.rglob('*') if p.is_file() and not p.name=='checksums.json'}
    (snapshot/'checksums.json').write_text(json.dumps(checks,indent=2))
    assert all(digest(snapshot/name)==h for name,h in checks.items())
    for name,paths in [('BD-21-results',[p for p in OUT.iterdir() if p.is_file() and p.name not in {'PROGRESS.md','progress.html'}]),('BD-21-reference',list(snapshot.rglob('*')))]:
        file=Path(name+'.zip')
        with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED) as z:
            for item in paths:
                if item.is_file():z.write(item,item.relative_to(OUT))
        with zipfile.ZipFile(file) as z:
            assert not z.testzip()
            print(file,len(z.namelist()),file.stat().st_size)
if __name__=='__main__':package()
