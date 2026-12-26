"""Does the aleatoric variance sigma^2 rise where the dehazing error really is high?

For a run trained with use_aleatoric, on paired images (SOTS-Indoor: synthetic haze
like the head's training data; I-HAZE: real haze), at 256x256, RGB as in training:
the student's J and T go into the trained head, and sigma^2 is compared with the
true squared error |J - clean|^2 on 8x8 blocks (the router's leaf size).

Reported: Spearman correlation over all blocks, its mean over images, and how much
larger the true error is in the blocks the run discards (sigma^2 > tau_ale) than
in the blocks it keeps. PASS if both correlations are positive.

    python scripts/checks/check_aleatoric.py --exp v2_prism_final_v2
"""
import argparse
import csv
import os
import os.path as osp
import sys

import torch
import torch.nn.functional as F

HERE = osp.dirname(osp.abspath(__file__))
ROOT = osp.abspath(osp.join(HERE, '..', '..'))
sys.path[:0] = [ROOT, osp.join(ROOT, 'scripts'), osp.join(ROOT, 'scripts', 'eval')]

SETS = {'sots_indoor': ('Datasets/SOTS/indoor/hazy', 'Datasets/SOTS/indoor/gt_aligned'),
        'ihaze': ('Datasets/ihaze/I-HAZE/test/hazy', 'Datasets/ihaze/I-HAZE/test/clear')}


def ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype, device=x.device)
    return r


def spearman(a, b):
    a, b = ranks(a.double()), ranks(b.double())
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True, help='experiment name under experiments/')
    ap.add_argument('--kind', default='prism')
    ap.add_argument('--csv', default='results/aleatoric_check.csv')
    args = ap.parse_args()
    os.chdir(ROOT)
    import lucid_stream_eval as stream
    from lucid_nets import _light_packages, load_generator
    _light_packages()  # the full package __init__ imports the training data code, which fails here
    from corun_colabator.archs.aleatoric_head import AleatoricHead

    device = torch.device('cuda')
    models = f'experiments/{args.exp}/models'
    net = load_generator(args.kind, f'{models}/net_g_latest.pth', device)
    head = AleatoricHead().to(device).eval()
    path = f'{models}/net_ale_latest.pth'
    if not osp.exists(path):  # otherwise the last numbered save
        saved = [f for f in os.listdir(models) if f.startswith('net_ale_') and f[8:-4].isdigit()]
        path = osp.join(models, max(saved, key=lambda f: int(f[8:-4])))
    state = torch.load(path, map_location='cpu', weights_only=True)
    head.load_state_dict(state.get('params', state), strict=True)
    tau = float(head.tau_ale)

    rows, ok = [], True
    for name, (hazy_dir, gt_dir) in SETS.items():
        if not osp.isdir(hazy_dir):
            continue
        all_v, all_e, per_image = [], [], []
        for fname in sorted(os.listdir(hazy_dir)):
            gt_path = osp.join(gt_dir, fname.replace('_hazy', ''))
            lq = stream.read_tensor(osp.join(hazy_dir, fname), device, 256)
            gt = stream.read_tensor(gt_path, device, 256) if osp.exists(gt_path) else None
            if lq is None or gt is None:
                continue
            with torch.no_grad():
                scene, trans = net(lq, finetune=True)
                scene, trans = scene[0].clamp(0, 1), trans[0]
                var = head(lq, scene, trans).exp()
            err = ((gt - scene) ** 2).mean(dim=1, keepdim=True)
            v, e = F.avg_pool2d(var, 8).flatten(), F.avg_pool2d(err, 8).flatten()
            per_image.append(spearman(v, e))
            all_v.append(v)
            all_e.append(e)
        v, e = torch.cat(all_v), torch.cat(all_e)
        rho, rho_img = spearman(v, e), sum(per_image) / len(per_image)
        top = v > torch.quantile(v.float(), 0.9)
        cut = v > tau if tau == tau else top  # tau_ale is NaN if never set
        ratio = float(e[cut].mean() / e[~cut].mean()) if cut.any() and (~cut).any() else float('nan')
        top_ratio = float(e[top].mean() / e[~top].mean())
        good = rho > 0 and rho_img > 0
        ok &= good
        rows.append(dict(exp=args.exp, dataset=name, images=len(per_image), spearman_blocks=f'{rho:.4f}',
                         spearman_per_image=f'{rho_img:.4f}', tau_ale=f'{tau:.6g}',
                         discarded_frac=f'{float(cut.float().mean()):.4f}',
                         error_ratio_discarded_vs_kept=f'{ratio:.3f}', error_ratio_top10_vs_rest=f'{top_ratio:.3f}'))
        print(('PASS' if good else 'FAIL'), rows[-1], flush=True)
    if not rows:
        print('FAIL no paired data found')
        return 1
    new = not osp.exists(args.csv)
    with open(args.csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)
    print('PASS' if ok else 'FAIL', 'aleatoric variance vs true error')
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
