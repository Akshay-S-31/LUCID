"""Blend two generators of the same architecture: (1 - alpha) * A + alpha * B.

Used for the PRISM -> LUCID-on-PRISM trade-off (both start from the published PRISM, so
their weights lie in one basin and a straight-line blend stays a working model).

    python scripts/eval/interpolate_weights.py --a pretrained_weights/prism/s2.pth \
        --b experiments/v2_prism_final_lucid/models/net_g_latest.pth --alpha 0.5 --out blend.pth
"""
import argparse
import os
import os.path as osp

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='weights at alpha = 0')
    ap.add_argument('--b', required=True, help='weights at alpha = 1')
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    a = torch.load(args.a, map_location='cpu', weights_only=True)['params_ema']
    b = torch.load(args.b, map_location='cpu', weights_only=True)['params_ema']
    if set(a) != set(b):
        raise SystemExit(f'the two state dicts differ: only in a {sorted(set(a) - set(b))[:5]}, '
                         f'only in b {sorted(set(b) - set(a))[:5]}')
    out = {}
    for k in a:
        if a[k].shape != b[k].shape:
            raise SystemExit(f'shape mismatch at {k}: {tuple(a[k].shape)} vs {tuple(b[k].shape)}')
        out[k] = torch.lerp(a[k].float(), b[k].float(), args.alpha).to(a[k].dtype) if a[k].is_floating_point() \
            else b[k].clone()
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    torch.save({'params_ema': out}, args.out)
    print(f'PASS wrote {args.out}: alpha {args.alpha}, {len(out)} tensors')


if __name__ == '__main__':
    main()
