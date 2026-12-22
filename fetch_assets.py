"""Fetch the pinned Jiang et al. source, CLIP vocabulary and requested weights. No images."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
REV = '370f4e4a4280d7e345e44a1e0f125db9bc6687e3'
SOURCE = '2c45cf8ca796e02ffb719327c76402595f5057778323cd3d441c04fe972db819'
BPE = '924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
WEIGHTS = {
    'ViT-B-16': '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f',
    'RN50': 'afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762',
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def obtain(path, sha256, urls, offline):
    if path.is_file():
        if digest(path) != sha256:
            raise ValueError(f'Existing file has unexpected SHA-256: {path}')
        print('Verified', path.name)
        return
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        tmp = None
        try:
            print('Downloading', url, flush=True)
            req = urllib.request.Request(url, headers={'User-Agent': 'clip-selective-adaptation'})
            with urllib.request.urlopen(req, timeout=90) as response:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    tmp = Path(f.name)
                    shutil.copyfileobj(response, f, length=1024**2)
            if digest(tmp) != sha256:
                raise ValueError('SHA-256 mismatch')
            os.replace(tmp, path)
            print('Verified', path.name)
            return
        except (OSError, ValueError) as error:
            print(f'{url}: {error}')
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f'Download failed. Place the original file at {path} and retry.')


def setup_source(offline):
    upstream = ROOT / 'upstream'
    archive = upstream / 'selective-adaptation.zip'
    name = 'selective-adaptation-' + REV
    obtain(archive, SOURCE, [
        f'https://codeload.github.com/sirujiang/selective-adaptation/zip/{REV}',
        f'https://github.com/sirujiang/selective-adaptation/archive/{REV}.zip',
    ], offline)
    # Only extract from the verified archive. Preserve local edits and additional files.
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            rel = PurePosixPath(member.filename)
            if rel.parts[0] != name or '..' in rel.parts:
                raise ValueError(rel)
            dest = upstream / rel
            if not dest.resolve().is_relative_to(upstream.resolve()):
                raise ValueError(dest)
            data = z.read(member)
            if dest.exists():
                if dest.read_bytes() != data:
                    raise ValueError(f'Local changes detected at {dest}')
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
    return upstream / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Require predownloaded files.')
    parser.add_argument('--source-only', action='store_true', help='Skip weights and vocabulary.')
    parser.add_argument('--models', nargs='+', choices=WEIGHTS, default=list(WEIGHTS))
    args = parser.parse_args()
    src = setup_source(args.offline)
    if args.source_only:
        return
    (ROOT / 'data').mkdir(exist_ok=True)
    bpe = 'bpe_simple_vocab_16e6.txt.gz'
    obtain(src / 'clip' / bpe, BPE, [
        f'https://raw.githubusercontent.com/openai/CLIP/main/clip/{bpe}',
        f'https://openaipublic.blob.core.windows.net/clip/{bpe}',
    ], args.offline)
    for model in args.models:
        digest_value = WEIGHTS[model]
        tail = f'clip/models/{digest_value}/{model}.pt'
        obtain(ROOT / 'weights' / (model + '.pt'), digest_value, [
            f'https://openaipublic.blob.core.windows.net/{tail}',
            f'https://openaipublic.azureedge.net/{tail}',
        ], args.offline)


if __name__ == '__main__':
    main()
