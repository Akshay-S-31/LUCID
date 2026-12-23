"""Parameters, 1080p inference time and peak GPU memory of each generator.

LUCID changes training only, so a LUCID v2 model has exactly the cost of the
network it was trained on; this measures that network.

    python scripts/eval/efficiency_v2.py --model prism=<weights> --model corun=CORUN+.pth
"""
import argparse
import csv
import os
import os.path as osp
import sys
import time

import torch

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [osp.join(HERE, '..'), HERE]
from lucid_nets import load_generator  # noqa: E402


@torch.no_grad()
def measure(kind, weights, device, runs=20):
    net = load_generator(kind, weights, device)
    params = sum(p.numel() for p in net.parameters()) / 1e6
    x = torch.rand(1, 3, 1080, 1920, device=device)  # divisible by 8 and 16: no padding needed
    for _ in range(3):
        net(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for _ in range(runs):
        net(x)
    torch.cuda.synchronize()
    ms = (time.time() - start) / runs * 1000
    return dict(kind=kind, weights=weights, params_m=f'{params:.4f}', ms_1080p=f'{ms:.1f}',
                fps_1080p=f'{1000 / ms:.2f}', peak_mem_gb=f'{torch.cuda.max_memory_allocated() / 1e9:.2f}',
                gpu=torch.cuda.get_device_name(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', required=True, help='kind=weights')
    ap.add_argument('--csv', default='results/efficiency_v2.csv')
    args = ap.parse_args()
    device = torch.device('cuda')
    rows = []
    for spec in args.model:
        kind, weights = spec.split('=', 1)
        rows.append(measure(kind, weights, device))
        print(rows[-1], flush=True)
        torch.cuda.empty_cache()
    with open(args.csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())
