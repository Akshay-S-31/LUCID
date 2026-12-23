"""FADE (haze density, lower is better) on RTTS at native size for one checkpoint.

Uses PyFADE (pip package `fade-python`, from the CORUN / PRISM authors), the
implementation behind fade_results/run_fade_rtts.py. Each dehazed output is
rounded to 8 bits first, exactly what saving it as a PNG and scoring the file
would give, so the numbers compare with the FADE values in the LUCID paper.

    python scripts/eval/fade_v2.py --kind prism --weights <net_g.pth> --run v2_prism_final_v2
"""
import argparse
import csv
import glob
import os
import os.path as osp
import sys

import numpy as np
import torch

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [osp.join(HERE, '..'), HERE]
import lucid_stream_eval as stream  # noqa: E402
from lucid_nets import load_generator  # noqa: E402

RTTS = 'Datasets/RTTS/RTTS/JPEGImages'
COLUMNS = ['run', 'generator', 'weights', 'n', 'failed', 'fade', 'fade_min', 'fade_max']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['prism', 'corun', 'hazeflow'], required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--csv', default='results/fade_v2.csv')
    args = ap.parse_args()

    from pyfade import fade
    if osp.exists(args.csv):
        with open(args.csv, newline='') as f:
            if any(r['run'] == args.run for r in csv.DictReader(f)):
                print(f'{args.run} already scored')
                return 0
    device = torch.device('cuda')
    net = load_generator(args.kind, args.weights, device)
    if args.kind != 'corun':  # the wrappers apply each model's official padding
        stream.pad_to = lambda t, factor=8: (t, *t.shape[-2:])
    files = sorted(p for p in glob.glob(f'{RTTS}/*') if p.lower().endswith(('.jpg', '.jpeg', '.png')))[:args.limit]
    scores, failed = [], []
    for i, path in enumerate(files):
        try:
            lq = stream.read_tensor(path, device)
            out = stream.dehaze(net, lq)[0].permute(1, 2, 0).cpu().numpy()
            img = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)  # as written to a PNG
            scores.append(float(fade(img)))
        except Exception as exc:  # noqa: BLE001 - recorded, the rest goes on
            failed.append(f'{osp.basename(path)}: {type(exc).__name__}')
            torch.cuda.empty_cache()
        if (i + 1) % 500 == 0:
            print(f'{i + 1}/{len(files)}  running mean FADE {np.mean(scores):.4f}', flush=True)
    if not scores:
        print('no image could be scored:', failed[:3])
        return 1
    row = dict(run=args.run, generator=args.kind, weights=args.weights, n=len(scores), failed=len(failed),
               fade=f'{np.mean(scores):.4f}', fade_min=f'{min(scores):.4f}', fade_max=f'{max(scores):.4f}')
    new = not osp.exists(args.csv)
    os.makedirs(osp.dirname(args.csv), exist_ok=True)
    with open(args.csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(row, failed[:5])
    return 0


if __name__ == '__main__':
    sys.exit(main())
