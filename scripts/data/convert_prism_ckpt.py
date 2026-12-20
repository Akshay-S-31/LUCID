"""Convert the official PRISM checkpoints to the names PrismWrapper uses.

The result is loaded strictly before it is saved.

    python scripts/data/convert_prism_ckpt.py --src PRISM_S1.pth --dst pretrained_weights/prism/s1.pth
"""
import argparse
import os
import os.path as osp
import sys

import torch

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..')))
from lucid_nets import build_prism  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    args = ap.parse_args()
    # weights_only: a downloaded file may hold tensors and nothing else.
    ckpt = torch.load(args.src, map_location='cpu', weights_only=True)
    state = {f'net.{k}': v for k, v in ckpt['params_ema'].items()}
    net = build_prism()
    net.load_state_dict(state, strict=True)
    os.makedirs(osp.dirname(args.dst), exist_ok=True)
    torch.save({'params': state, 'params_ema': state}, args.dst + '.tmp')
    os.replace(args.dst + '.tmp', args.dst)  # an interrupted save must not look finished
    print(f'OK {args.src} ({sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters) -> {args.dst}')


if __name__ == '__main__':
    main()
