"""Fetch the upstream ImageNet-R tarball with resumable, verified byte ranges."""
import hashlib
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, build_opener

ROOT=Path(__file__).resolve().parent
URL='https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar'
SIZE=2191079936
SHA='18c6bf493b39a0d975d48e587437f562caab9c52ae6327dcfa9dd8eb54aa1b52'
TAR=ROOT/'data'/'imagenet-r.tar'
TMP=ROOT/'tmp'/'imagenet_r_chunks'
CHUNK=8*1024*1024
COUNT=(SIZE+CHUNK-1)//CHUNK
CURL=shutil.which('curl.exe')

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def curl_range(p,lo,hi):
    out=p.with_suffix('.transfer')
    head=p.with_suffix('.headers')
    try:
        subprocess.run([CURL,'-fsSL','--range',f'{lo}-{hi}','--connect-timeout','15',
            '--max-time','75','-o',str(out),'-D',str(head),URL],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        headers=head.read_text(encoding='latin1').lower().splitlines()
        if f'content-range: bytes {lo}-{hi}/{SIZE}' not in headers or out.stat().st_size!=hi-lo+1:
            raise ValueError('unexpected byte range')
        out.replace(p)
    finally:
        head.unlink(missing_ok=True)
        out.unlink(missing_ok=True)

def fetch(i):
    lo=i*CHUNK
    hi=min(SIZE,lo+CHUNK)-1
    p=TMP/f'{i:04}.chunk'
    if p.exists() and p.stat().st_size==hi-lo+1: return p
    part=p.with_suffix('.part')
    for k in range(10):
        try:
            offset=part.stat().st_size if part.exists() else 0
            if not offset and CURL and k%3!=2:
                curl_range(p,lo,hi)
                part.unlink(missing_ok=True)
                return p
            if offset>hi-lo+1:
                raise ValueError('part length')
            if offset!=hi-lo+1:
                start=lo+offset
                req=Request(URL,headers={'Range':f'bytes={start}-{hi}','Accept-Encoding':'identity'})
                # Re-read the active system network settings for each resumed range.
                with build_opener().open(req,timeout=60) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{hi}/{SIZE}':
                        raise ValueError((r.status,r.headers.get('Content-Range')))
                    with part.open('ab') as out:
                        while True:
                            block=r.read(256*1024)
                            if not block: break
                            out.write(block)
                if part.stat().st_size!=hi-lo+1: raise IOError('incomplete range')
            part.replace(p)
            return p
        except Exception as ex:
            print('Retry',i,k,str(ex),flush=True)
            if k==9: raise
            time.sleep(min(2**k,20))

def main():
    TAR.parent.mkdir(parents=True, exist_ok=True)
    if TAR.exists():
        if digest(TAR)!=SHA: raise ValueError('Existing archive hash mismatch')
        print('Verified existing ImageNet-R archive')
        return
    TMP.mkdir(parents=True,exist_ok=True)
    print('Source',URL,'bytes',SIZE,flush=True)
    t0=time.monotonic()
    with ThreadPoolExecutor(max_workers=5) as pool:
        fs=[pool.submit(fetch,i) for i in range(COUNT)]
        n=0
        try:
            for j,f in enumerate(as_completed(fs),1):
                n+=f.result().stat().st_size
                if j==1 or j%5==0 or j==COUNT:
                    print(f'{j}/{COUNT} chunks, {n/SIZE*100:.1f}%, {time.monotonic()-t0:.1f}s',flush=True)
        except Exception:
            for task in fs: task.cancel()
            raise
    tmp=TMP/'joined.tar'
    with tmp.open('wb') as out:
        for f in fs: out.write(f.result().read_bytes())
    if tmp.stat().st_size!=SIZE or digest(tmp)!=SHA: raise ValueError('Unexpected SHA256 of source tar file')
    tmp.rename(TAR)
    print('Verified',SHA,flush=True)
    for f in fs: f.result().unlink()
    TMP.rmdir()

if __name__=='__main__': main()
