"""Evaluate a CORUN or HazeFlow checkpoint on every available test set.

Inputs are RGB, as in training. `--sizes 256` uses the pipeline behind the
recorded SOTS-Indoor and RTTS values in results/experiments.csv; size 0 is
native resolution. Nothing is written except one CSV row per set and size.

    python scripts/eval/eval_v2.py --kind hazeflow --weights <net_g.pth> --run lucid_v1
"""
import argparse
import csv
import os
import os.path as osp
import sys

import torch

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [osp.join(HERE, '..'), HERE]
import lucid_stream_eval as stream  # noqa: E402
from lucid_nets import load_generator  # noqa: E402

PAIRED, BLIND = ['psnr', 'ssim', 'lpips'], ['brisque', 'nima']
SETS = {
    'sots_indoor': ('Datasets/SOTS/indoor/hazy', 'Datasets/SOTS/indoor/gt_aligned', PAIRED),
    'sots_outdoor': ('Datasets/SOTS/outdoor/hazy', 'Datasets/SOTS/outdoor/gt', PAIRED),
    'ihaze_test': ('Datasets/ihaze/I-HAZE/test/hazy', 'Datasets/ihaze/I-HAZE/test/clear', PAIRED),
    'ohaze_test': ('Datasets/ohaze_v2_test/hazy', 'Datasets/ohaze_v2_test/gt', PAIRED),
    'nhhaze': ('Datasets/nhhaze/hazy', 'Datasets/nhhaze/gt', PAIRED),
    'rtts': ('Datasets/RTTS/RTTS/JPEGImages', None, BLIND),
}
COLUMNS = ['run', 'generator', 'weights', 'dataset', 'size', 'n', 'psnr', 'ssim', 'lpips', 'brisque', 'nima', 'warnings']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['corun', 'hazeflow'], required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--sizes', default='256,0')
    ap.add_argument('--datasets', default=','.join(SETS))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--csv', default='results/ablation_v2.csv')
    args = ap.parse_args()

    import pyiqa
    device = torch.device('cuda')
    net = load_generator(args.kind, args.weights, device)
    metrics = {}

    def metric(name):
        if name not in metrics:
            m = pyiqa.create_metric(name, device=device)
            metrics[name] = lambda *x: m(*[t for t in x if t is not None]).item()
        return metrics[name]

    os.makedirs(osp.dirname(args.csv), exist_ok=True)
    new = not osp.exists(args.csv)
    done = set()
    if not new:  # continue an interrupted evaluation
        with open(args.csv, newline='') as f:
            done = {(r['run'], r['dataset'], r['size']) for r in csv.DictReader(f)}
    with open(args.csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        for name in args.datasets.split(','):
            hazy, gt, names = SETS[name]
            if not osp.isdir(hazy):
                print(f'SKIP {name}: {hazy} not found')
                continue
            for size in (int(s) for s in args.sizes.split(',')):
                if (args.run, name, str(size or 'native')) in done:
                    continue
                means, diag = stream.evaluate(net, device, f'{name}@{size or "native"}', hazy, gt, size or None,
                                              {m: (metric(m), m in PAIRED) for m in names}, args.limit)
                warns = stream.flag_row(name, means, diag)
                row = dict(run=args.run, generator=args.kind, weights=args.weights, dataset=name,
                           size=size or 'native', n=max(diag['counts'].values()), warnings='; '.join(warns))
                row.update({k: f'{v:.4f}' for k, v in means.items()})
                writer.writerow(row)
                f.flush()
                print(row)


if __name__ == '__main__':
    main()
