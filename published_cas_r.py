"""Verify the label-free ImageNet-R snapshot and restore it into a fresh local run."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / 'published' / 'imagenet-r' / 'ViT-B-16'
RUN = ROOT / 'results' / 'cas_imagenet_r'
SUMS_SHA256 = 'c3ac4a4c467a100f3625f1da10ec0fce202d397c4f67b647b3b413e2239d1327'
ORIGINAL_SHA256 = 'c4cc6fed93c02abe3bdb20d509190fa9dd975f9254fafd41039f1dd98309a427'
DONE = 11250


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_snapshot():
    manifest = (SNAPSHOT / 'SHA256SUMS').read_bytes()
    require(sha(manifest) == SUMS_SHA256, 'Published checksum list changed')
    files = {}
    for line in manifest.decode('ascii').splitlines():
        expected, name = line.split('  ')
        content = (SNAPSHOT / name).read_bytes()
        require(sha(content) == expected, f'Checksum mismatch: {name}')
        files[name] = content
    info = json.loads(files['progress.json'])
    with np.load(io.BytesIO(files['resume.npz']), allow_pickle=False) as z:
        arrays = {k: z[k] for k in ('stats', 'states', 'config', 'elapsed', 'start')}
    stats, states = arrays['stats'], arrays['states']
    config = json.loads(arrays['config'].item())
    require(config == info['config'] and config['arch'] == 'ViT-B-16'
            and config['dataset'] == 'ImageNet-R', 'Snapshot configuration mismatch')
    require(info['done'] == DONE and info['total'] == 30000 and not info['complete'],
            'Unexpected resume position')
    require(stats.shape == (DONE, 10) and np.isfinite(stats).all()
            and (stats[:, 1] == -1).all() and np.array_equal(stats[:, 0], np.arange(DONE)),
            'Invalid published predictions')
    require(states.shape == (4, 5056) and states.dtype == np.uint8, 'Invalid RNG states')
    require(np.array_equal(stats[:, 7], np.random.RandomState(0).rand(DONE)),
            'Random selector state does not match the prefix')
    replay = {f'amp_rng/{i}.npy' for i in np.flatnonzero(stats[:, 8])}
    require(len(replay) == info['amp_skips'] == 28
            and set(files) == replay | {'resume.npz', 'progress.json'}, 'Missing AMP states')
    for name in replay:
        state = np.load(io.BytesIO(files[name]), allow_pickle=False)
        require(state.shape == (5056,) and state.dtype == np.uint8, f'Invalid state: {name}')
    return info, arrays, files


def rebuild(arrays, targets):
    """Recover labels only in memory. The full archive must equal the original byte for byte."""
    require(len(targets) == 30000, 'Expected all 30,000 local ImageNet-R labels')
    arrays['stats'][:, 1] = targets[:DONE]
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    require(sha(data) == ORIGINAL_SHA256,
            'Reconstruction failed. Check the dataset order and use NumPy 1.26.4.')
    return data


def restore(dest, cfg, targets):
    """Called after the loader verifies image order, weight hash and runtime configuration."""
    if dest.exists():
        raise FileExistsError(f'Local output exists. Refusing to overwrite {dest}')
    info, arrays, files = read_snapshot()
    saved = info['config']
    diff = sorted(k for k in cfg.keys() | saved.keys() if cfg.get(k) != saved.get(k))
    require(cfg == saved, f'Published snapshot incompatible: {diff}. '
            'Use a matching environment or start a separate run without --resume-published.')
    data = rebuild(arrays, targets)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / 'ViT-B-16'
        (staging / 'amp_rng').mkdir(parents=True)
        for name, content in files.items():
            (staging / name).write_bytes(data if name == 'resume.npz' else content)
        if dest.exists():
            raise FileExistsError(dest)
        staging.rename(dest)
    print('Restored published ImageNet-R ViT-B/16 snapshot. Next image: 11,251.', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Read-only check. Does not run inference.')
    parser.add_argument('--check-data', action='store_true',
                        help='After prepare_cas_r.py, reconstruct in memory and compare SHA-256.')
    args = parser.parse_args()
    info, arrays, _ = read_snapshot()
    print('Verified 11,250 predictions, four augmentation streams and 28 AMP states.')
    if args.check_data:
        with (RUN / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
            order = [(row['file'], int(row['label'])) for row in csv.DictReader(f)]
        require(sha(json.dumps(order).encode()) == info['config']['manifest_sha256'],
                'Local manifest is not in the expected order')
        rebuild(arrays, [y for _, y in order])
        print('Original checkpoint exactly reconstructed in memory. No files changed.')


if __name__ == '__main__':
    main()
