"""Build the LUCID ablation table from results/experiments.csv.

Reads the rows that scripts/analysis/run_ablations.py appends (one per
variant per dataset, experiment_id ablation_<variant>), keeps the latest row
for each (variant, dataset), and prints a Markdown table with the change from
the `full` control next to each metric.

Usage:
    python3 scripts/analysis/ablation_table.py                 # Markdown to stdout
    python3 scripts/analysis/ablation_table.py --out results/ablation_table.md
    python3 scripts/analysis/ablation_table.py --latex         # booktabs rows
"""

import argparse
import csv
import os
import sys

CSV = os.path.join('results', 'experiments.csv')

ORDER = ['full', 'no_quadtree', 'no_mc_dropout',
         'tau_q_0.07', 'tau_q_0.20', 'tau_crit_0.15', 'tau_crit_0.30']

# (dataset, metric, higher_is_better)
COLUMNS = [
    ('sots_indoor', 'psnr', True),
    ('sots_indoor', 'ssim', True),
    ('sots_indoor', 'lpips', False),
    ('rtts', 'brisque', False),
    ('rtts', 'nima', True),
]

LABELS = {
    'full': 'LUCID (full)',
    'no_quadtree': 'w/o quadtree router',
    'no_mc_dropout': 'w/o MC dropout (K=1)',
    'tau_q_0.07': 'tau_q = 0.07',
    'tau_q_0.20': 'tau_q = 0.20',
    'tau_crit_0.15': 'tau_crit = 0.15',
    'tau_crit_0.30': 'tau_crit = 0.30',
}


def load(path):
    """{variant: {'_flagged': bool, '_retention': str, dataset: row}}, latest row wins."""
    out = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            eid = row.get('experiment_id', '')
            flagged = '[FLAGGED]' in eid
            eid = eid.replace('[FLAGGED]', '').strip()
            if not eid.startswith('ablation_'):
                continue
            name = eid[len('ablation_'):]
            v = out.setdefault(name, {'_flagged': False, '_retention': ''})
            v[row['dataset']] = row
            v['_flagged'] = v['_flagged'] or flagged
            if row.get('data_retention_mean'):
                v['_retention'] = row['data_retention_mean']
    return out


def num(v, ds, m):
    try:
        return float(v[ds][m])
    except (KeyError, TypeError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--csv', default=CSV)
    p.add_argument('--out', default=None, help='also write the table to this file')
    p.add_argument('--latex', action='store_true', help='emit LaTeX rows instead')
    args = p.parse_args()

    if not os.path.isfile(args.csv):
        sys.exit(f'{args.csv} not found; run scripts/analysis/run_ablations.py first')
    data = load(args.csv)
    if not data:
        sys.exit(f'no ablation_* rows in {args.csv}')

    names = [n for n in ORDER if n in data] + sorted(n for n in data if n not in ORDER)
    ctrl = data.get('full')

    def cell(n, ds, m, hib):
        x = num(data[n], ds, m)
        if x is None:
            return '-'
        prec = 2 if m in ('psnr', 'brisque') else 4 if m in ('ssim', 'lpips') else 3
        s = f'{x:.{prec}f}'
        c = num(ctrl, ds, m) if ctrl and n != 'full' else None
        if c is not None:
            d = x - c
            better = (d > 0) == hib if d else None
            mark = '' if better is None else (' ↑' if better else ' ↓')
            s += f' ({d:+.{prec}f}{mark})' if not args.latex else f' ({d:+.{prec}f})'
        return s

    heads = ['Variant'] + [f'{m.upper()} ({"SOTS" if ds == "sots_indoor" else "RTTS"}) '
                           f'{"↑" if hib else "↓"}' for ds, m, hib in COLUMNS] + ['Retention']
    lines = []
    if args.latex:
        for n in names:
            cells = [LABELS.get(n, n)] + [cell(n, *c) for c in COLUMNS] + [data[n]['_retention'] or '-']
            lines.append(' & '.join(cells).replace('tau_', '$\\tau_').replace(' =', '$ =') + ' \\\\')
    else:
        lines.append('| ' + ' | '.join(heads) + ' |')
        lines.append('|' + '---|' * len(heads))
        for n in names:
            label = LABELS.get(n, n) + (' ⚠ flagged' if data[n]['_flagged'] else '')
            cells = [label] + [cell(n, *c) for c in COLUMNS] + [data[n]['_retention'] or '-']
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
        lines.append('Deltas are relative to LUCID (full); ↑/↓ after a delta marks better/worse. '
                     'Retention is the mean fraction of pseudo-label pixels kept during training.')
        missing = [n for n in ORDER if n not in data]
        if missing:
            lines.append(f'Missing variants: {", ".join(missing)}.')

    text = '\n'.join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
