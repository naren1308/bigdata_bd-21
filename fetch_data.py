"""Recreate public data inputs from the exact hashes of this run."""
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import quote
import json,hashlib,shutil

def checksum(file):
    with file.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()

def download(url,output,digest):
    if output.exists():
        if checksum(output)!=digest:
            raise ValueError(f'Existing file differs from expected release: {output}')
        return
    pending=output.with_suffix('.fetching')
    for _ in range(5):
        offset=pending.stat().st_size if pending.exists() else 0
        req=Request(url,headers={'Range':f'bytes={offset}-'})
        with urlopen(req,timeout=180) as response:
            if response.status==206 and not response.headers['Content-Range'].startswith(f'bytes {offset}-'):
                raise ValueError('Incorrect byte offset')
            with pending.open('ab' if response.status==206 else 'wb') as stream:
                shutil.copyfileobj(response,stream)
        if checksum(pending)==digest:
            pending.replace(output)
            return
    raise ValueError(f'Checksum failed for {output}')

if __name__=='__main__':
    Path('data').mkdir(exist_ok=True)
    for name,meta in json.loads(Path('sources.json').read_text()).items():
        download(meta['url'],Path('data',name),meta['sha256'])
        print('verified',name)
