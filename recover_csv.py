from pathlib import Path
from urllib.request import urlopen,Request
import json
from concurrent.futures import ThreadPoolExecutor
import hashlib
url='https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/'
files=json.load(urlopen('https://huggingface.co/api/datasets/c01dsnap/CIC-IDS2017/tree/main'))
def fetch(meta):
    name=meta['path']
    if not name.endswith('.csv'): return
    path=Path('data',name)
    if name.startswith('Wednesday'):return
    print(name,meta['size'],path.stat().st_size)
    for attempt in range(6):
        start=path.stat().st_size
        if start==meta['size']:break
        try:
            with urlopen(Request(url+name,headers={'Range':f'bytes={start}-'}),timeout=120) as stream:
                print(name,stream.status,stream.headers.get('Content-Range'))
                if stream.status==200:
                    if stream.read(start)!=path.read_bytes():raise ValueError('prefix mismatch')
                elif not stream.headers['Content-Range'].startswith(f'bytes {start}-'):raise ValueError('range')
                with path.open('ab') as dest:
                    while chunk:=stream.read(1024*128):
                        dest.write(chunk)
        except Exception as error:print(name,error)
    assert path.stat().st_size==meta['size']
    if 'lfs' in meta:assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['lfs']['oid']
    print('verified',name)
with ThreadPoolExecutor(6) as pool:
    list(pool.map(fetch,files))
