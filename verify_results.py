"""Recalculate the published ImageNet-A metrics from scores and correctness flags only."""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'published' / 'imagenet-a'
MODELS = {'ViT-B-16': 'ViT-B/16', 'RN50': 'RN50'}
SELECTORS = ['CAS', 'Random', 'Energy', 'MCM']
BUDGETS = (10, 30, 50, 70)
N = 7500


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def compare(model, strategy, budget, row, mask, zero, full, scores):
    key = (model, strategy, budget)
    correct = int(np.where(mask, full, zero).sum())
    expected = {
        'n': N, 'correct': correct, 'adapted': int(mask.sum()), 'skip_pct': 100-budget,
        'wrong_to_correct': int((mask & ~zero & full).sum()),
        'correct_to_wrong': int((mask & zero & ~full).sum()),
        'amp_skips_in_budget': int(scores['amp_skip'][mask].sum()),
        'cas_fp32_in_budget': int(scores['cas_fp32'][mask].sum()),
        'top1_pct': round(100*correct/N, 6),
        'delta_zs_pp': round(100*(correct-int(zero.sum()))/N, 6),
        'delta_full_pp': round(100*(correct-int(full.sum()))/N, 6),
    }
    require(mask.sum() == N*budget//100, f'{key}: incorrect budget size')
    require(row['dataset'] == 'ImageNet-A' and row['seed'] == '1', f'{key}: bad metadata')
    for column, value in expected.items():
        require(float(row[column]) == value, f'{key}: {column} expected {value}, got {row[column]}')
    return 100*correct/N


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official', action='store_true',
                        help='Also run the released skip rule and check AUC and AEP.')
    args = parser.parse_args()
    require(np.__version__ == '1.24.3', 'Use NumPy 1.24.3 for the original tie ordering.')
    if args.official:
        from report_cas_a import official
    rows = read('ImageNet-A_CAS_Top1.csv')
    table = {(r['model'], r['strategy'], int(r['budget_pct'])): r for r in rows}
    metrics = {(r['model'], r['strategy']): r for r in read('selector_metrics.csv')}
    require(len(table) == len(rows) == 36, 'Incorrect number of result rows')
    for arch, model in MODELS.items():
        scores = np.genfromtxt(DATA / f'{arch}_scores.csv', delimiter=',', names=True)
        require(len(scores) == N and np.array_equal(scores['index'], np.arange(N)), 'Bad row order')
        for field in scores.dtype.names:
            require(np.isfinite(scores[field]).all(), f'Non-finite values in {field}')
        for field in ('zs_correct', 'tta_correct', 'amp_skip', 'cas_fp32'):
            require(np.isin(scores[field], [0, 1]).all(), f'Bad flag in {field}')
        zero = scores['zs_correct'].astype(bool)
        full = scores['tta_correct'].astype(bool)
        for b, strategy in ((0, 'Zero-shot CLIP'), (100, 'Full TPT')):
            mask = np.full(N, b == 100)
            compare(model, strategy, b, table[model, strategy, b], mask, zero, full, scores)
        for strategy in SELECTORS:
            values = scores[strategy.lower()]
            order = np.argsort(values)
            if args.official:
                # These metrics only compare predictions for equality with the target.
                # Use True as target and the recorded correctness flags as predictions.
                samples = [dict(metric=float(v), target=True, zs_pred=bool(z), tta_pred=bool(t))
                           for v,z,t in zip(values, zero, full)]
                reference = official.compute_skip_metrics(samples)
                m = metrics[model, strategy]
                for field, value in [('auc_pct', 100*reference['auc']), ('aep_pct', reference['aep'])]:
                    require(abs(value-float(m[field])) < 1e-6, f'{model} {strategy} {field}')
            points = []
            for b in BUDGETS:
                mask = np.zeros(N, bool)
                mask[order[:N*b//100]] = True
                acc = compare(model, strategy, b, table[model, strategy, b], mask, zero, full, scores)
                if args.official:
                    ref = official.compute_acc_at_skip_rate(samples, (100-b)/100)
                    require(abs(ref-acc) < 1e-8, f'{model} {strategy} {b}% official mismatch')
                points.append(f'{acc:.2f}%')
            print(f'{model:9} {strategy:7}', '  '.join(points))
    print('Verified 32 budget points and 4 baselines.')
    if args.official:
        print('Official skip accuracies and 8 AUC/AEP pairs match.')


if __name__ == '__main__':
    main()
