"""Extract and audit only the official ImageNet-R images. Never change ImageNet-A data."""
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import zipfile
from get_imagenet_r import ROOT, TAR, SIZE, URL, SHA, digest

REV='370f4e4a4280d7e345e44a1e0f125db9bc6687e3'
SRC=ROOT/'upstream'/('selective-adaptation-'+REV)
sys.path.insert(0,str(SRC))
from data.imagenet_variants import imagenet_r_mask,all_wnids
from data.imagnet_prompts import imagenet_classes

N=30000
DATA=ROOT/'data'/'imagenet-r'
OUT=ROOT/'results'/'cas_imagenet_r'
IDS=[i for i,use in enumerate(imagenet_r_mask) if use]
CLASSES=[all_wnids[i] for i in IDS]
EXTS={'.jpeg','.jpg','.png','.bmp','.tif','.tiff','.webp','.pgm','.ppm'}

def prepare():
    if len(IDS)!=200 or len(imagenet_r_mask)!=1000 or CLASSES!=sorted(set(CLASSES)):
        raise ValueError('ImageNet-R label order error')
    if TAR.stat().st_size!=SIZE or digest(TAR)!=SHA:
        raise ValueError('Verify the R archive first')
    print('ImageNet-R archive hash verified',SHA,flush=True)
    source=ROOT/'upstream'/'selective-adaptation.zip'
    source_hash=digest(source)
    if source_hash!='2c45cf8ca796e02ffb719327c76402595f5057778323cd3d441c04fe972db819':
        raise ValueError('unexpected upstream source')
    checked=0
    with zipfile.ZipFile(source) as z:
        for key in z.namelist():
            if key.endswith(('.py','run.sh','requirements.txt')):
                if not key.startswith(SRC.name+'/') or (ROOT/'upstream'/key).read_bytes()!=z.read(key):
                    raise ValueError('source differs from pinned archive: '+key)
                checked+=1
    OUT.mkdir(exist_ok=True,parents=True)
    DATA.mkdir(exist_ok=True,parents=True)
    if DATA.is_symlink() or DATA.resolve().parent!=(ROOT/'data').resolve():
        raise ValueError('unexpected data destination')
    for label in CLASSES:
        d=DATA/label
        d.mkdir(exist_ok=True)
        if d.is_symlink() or d.resolve().parent!=DATA.resolve():
            raise ValueError('unexpected class path')
    hashes={}
    keys=set()
    with tarfile.open(TAR,'r|',bufsize=1024**2) as tf:
        for item in tf:
            p=PurePosixPath(item.name)
            if not item.isfile() or p.suffix.lower() not in EXTS: continue
            if (len(p.parts)!=3 or p.parts[0]!='imagenet-r' or p.parts[1] not in CLASSES
                    or not re.fullmatch(r'[a-zA-Z0-9 _.,()\-]+',p.name) or p.name.startswith('._')
                    or item.size>64*1024*1024):
                raise ValueError('unexpected image path '+item.name)
            rel=p.relative_to('imagenet-r').as_posix()
            if rel.casefold() in keys: raise ValueError('duplicate file '+rel)
            keys.add(rel.casefold())
            raw=tf.extractfile(item).read()
            dst=DATA/rel
            if dst.is_symlink(): raise ValueError('unexpected link '+rel)
            if not dst.exists():
                part=dst.with_name(dst.name+'.cas_new')
                if part.is_symlink(): raise ValueError('unexpected temporary link')
                with part.open('wb') as f: f.write(raw)
                part.rename(dst)
            if dst.read_bytes()!=raw: raise ValueError('existing file differs '+rel)
            hashes[rel]=hashlib.sha256(raw).hexdigest()
            if len(hashes)%2500==0: print('verified image bytes',len(hashes),'/',N,flush=True)
    labels={n:i for i,n in enumerate(CLASSES)}
    manifest=[(rel,labels[rel.split('/')[0]]) for rel in sorted(hashes)]
    if len(manifest)!=N or len(set(i for rel,i in manifest))!=len(IDS):
        raise ValueError(f'Expected 30000 images in 200 classes; found {len(manifest)}')
    meta=dict(url=URL,archive_sha256=SHA,images=N,classes=len(IDS),source_commit=REV,
        source_zip_sha256=source_hash,verified_source_files=checked,
        manifest_sha256=hashlib.sha256(json.dumps(manifest).encode()).hexdigest())
    tmp=OUT/'manifest.csv.tmp'
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(('index','label','wnid','name','file','sha256'))
        for index,(relative,k) in enumerate(manifest):
            w.writerow((index,k,CLASSES[k],imagenet_classes[IDS[k]],relative,hashes[relative]))
    tmp.replace(OUT/'manifest.csv')
    tmp=OUT/'audit.json.tmp'
    tmp.write_text(json.dumps(meta,indent=2),encoding='utf8')
    tmp.replace(OUT/'audit.json')
    print('Verified ImageNet-R inputs',json.dumps(meta),flush=True)

if __name__=='__main__': prepare()
