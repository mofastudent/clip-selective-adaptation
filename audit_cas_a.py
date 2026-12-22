"""Check ImageNet-A bytes against the original archive and the class / row order against CAS."""
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
REF = '370f4e4a4280d7e345e44a1e0f125db9bc6687e3'
SRC = ROOT/'upstream'/('selective-adaptation-'+REF)
sys.path.insert(0,str(SRC))
from data.imagenet_variants import imagenet_a_mask, all_wnids
from data.imagnet_prompts import imagenet_classes

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O to run the integrity checks.')
    archive=ROOT/'data'/'imagenet-a.tar'
    archive_hash=sha256(archive)
    assert archive_hash=='3bb3632277e6ba6392ea64c02ddbf4dd2266c9caffd6bc09c9656d28f012589e'
    source=ROOT/'upstream'/'selective-adaptation.zip'
    if sha256(source)!='2c45cf8ca796e02ffb719327c76402595f5057778323cd3d441c04fe972db819':
        raise ValueError('unexpected upstream source')
    with zipfile.ZipFile(source) as z:
        checked=0
        for name in z.namelist():
            if name.endswith(('.py','run.sh','requirements.txt')):
                assert name.startswith(SRC.name+'/')
                assert (ROOT/'upstream'/name).read_bytes()==z.read(name),name
                checked+=1
    hashes={}
    with tarfile.open(archive,'r|*') as t:
        for item in t:
            file=PurePosixPath(item.name)
            if not item.isfile() or file.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
            assert len(file.parts)==3 and file.parts[0]=='imagenet-a'
            rel=file.relative_to('imagenet-a').as_posix()
            assert rel not in hashes
            raw=t.extractfile(item).read()
            assert raw==(ROOT/'data'/file).read_bytes(),rel
            hashes[rel]=hashlib.sha256(raw).hexdigest()
    assert len(hashes)==7500
    wnids=sorted(set(f.split('/')[0] for f in hashes))
    assert len(wnids)==200 and wnids==[all_wnids[x] for x in imagenet_a_mask]
    manifest=[(f,wnids.index(f.split('/')[0])) for f in sorted(hashes)]
    meta=dict(archive_sha256=archive_hash,images=len(manifest),classes=len(wnids),source_commit=REF,
              source_zip_sha256=sha256(source),verified_source_files=checked,
              manifest_sha256=hashlib.sha256(json.dumps(manifest).encode()).hexdigest())
    out=ROOT/'results'/'cas_imagenet_a'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'manifest.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(('index','label','wnid','name','file','sha256'))
        for index,(name,k) in enumerate(manifest):
            w.writerow((index,k,wnids[k],imagenet_classes[imagenet_a_mask[k]],name,hashes[name]))
    (out/'audit.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(json.dumps(meta,indent=2))

if __name__=='__main__': main()
