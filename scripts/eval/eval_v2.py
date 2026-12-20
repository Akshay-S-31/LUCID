"""Evaluate a PRISM, CORUN or HazeFlow checkpoint on every available test set.

Inputs are RGB, as in training. `--sizes 256` uses the pipeline behind the
recorded SOTS-Indoor and RTTS values in results/experiments.csv; size 0 is
native resolution, where RTTS also gets the metrics of the PRISM paper. Nothing
is written except one CSV row per set and size.

I-HAZE and O-HAZE photos are up to 16 MP, which no generator here fits on 24 GB.
Their native rows are replaced by `max1600`: longer side reduced to 1600 pixels,
aspect ratio kept, hazy and clean image alike.

    python scripts/eval/eval_v2.py --kind hazeflow --weights <net_g.pth> --run lucid_v1
"""
import argparse
import csv
import os
import os.path as osp
import sys

import cv2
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
CAP, CAPPED = 1600, ('ihaze_test', 'ohaze_test')
# Reported by the PRISM paper on RTTS at native size. NIMA is its VGG16-AVA variant.
PAPER = {'nima_vgg': ('nima', dict(base_model_name='vgg16', train_dataset='ava', num_classes=10)),
         'musiq': ('musiq', {}), 'paq2piq': ('paq2piq', {}), 'clipiqa': ('clipiqa', {})}
COLUMNS = ['run', 'generator', 'weights', 'dataset', 'size', 'n', 'psnr', 'ssim', 'lpips', 'brisque', 'nima',
           *PAPER, 'warnings']


def read_rows(path):
    """Existing rows, with the file brought up to the current columns."""
    if not osp.exists(path):
        return []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        rows, old = list(reader), reader.fieldnames
    if old != COLUMNS:
        with open(path + '.tmp', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, restval='', extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(path + '.tmp', path)
    return rows


def capped_reader(read):
    """Wrap the image reader so that native images stay within CAP pixels a side."""
    def reader(path, device, size=None):
        if size:
            return read(path, device, size)
        img = read(path, 'cpu')
        if img is not None and max(img.shape[-2:]) > CAP:
            h, w = img.shape[-2:]
            new = (round(w * CAP / max(h, w)), round(h * CAP / max(h, w)))
            arr = cv2.resize(img[0].permute(1, 2, 0).numpy(), new, interpolation=cv2.INTER_AREA)
            img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return None if img is None else img.contiguous().to(device)
    return reader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['prism', 'corun', 'hazeflow'], required=True)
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
    if args.kind != 'corun':  # the wrappers apply each model's official padding
        stream.pad_to = lambda t, factor=8: (t, *t.shape[-2:])
    metrics = {}
    read = stream.read_tensor

    def metric(name):
        if name not in metrics:
            base, options = PAPER.get(name, (name, {}))
            m = pyiqa.create_metric(base, device=device, **options)
            metrics[name] = lambda *x: m(*[t for t in x if t is not None]).item()
        return metrics[name]

    os.makedirs(osp.dirname(args.csv), exist_ok=True)
    new = not osp.exists(args.csv)
    # Continue an interrupted evaluation.
    done = {(r['run'], r['dataset'], r['size']) for r in read_rows(args.csv)}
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
                capped = not size and name in CAPPED
                label = str(size) if size else f'max{CAP}' if capped else 'native'
                if (args.run, name, label) in done:
                    continue
                stream.read_tensor = capped_reader(read) if capped else read
                torch.cuda.empty_cache()
                scores = list(names)
                for extra in PAPER if name == 'rtts' and not size else ():
                    try:
                        metric(extra)
                        scores.append(extra)
                    except Exception as exc:  # noqa: BLE001 - its weights may not be cached
                        print(f'SKIP metric {extra}: {type(exc).__name__}: {exc}')
                means, diag = stream.evaluate(net, device, f'{name}@{label}', hazy, gt, size or None,
                                              {m: (metric(m), m in PAIRED) for m in scores}, args.limit)
                warns = stream.flag_row(name, means, diag)
                row = dict(run=args.run, generator=args.kind, weights=args.weights, dataset=name,
                           size=label, n=max(diag['counts'].values()), warnings='; '.join(warns))
                row.update({k: f'{v:.4f}' for k, v in means.items()})
                writer.writerow(row)
                f.flush()
                print(row)


if __name__ == '__main__':
    main()
