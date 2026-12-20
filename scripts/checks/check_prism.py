"""PASS/FAIL: the wrapper reproduces PRISM's official inference, and dropout is teacher-only.

Uses a few URHI training images, never a test set.
"""
import argparse
import os.path as osp
import sys
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..', '..'))
sys.path.insert(0, osp.join(ROOT, 'scripts'))
from lucid_nets import load_generator  # noqa: E402


def psnr(a, b):
    return -10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-12)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True, help='official checkpoint')
    ap.add_argument('--converted', required=True)
    args = ap.parse_args()
    device = torch.device('cuda')
    net = load_generator('prism', args.converted, device)
    from corun_colabator.archs.corun_arch import disable_mc_dropout, enable_mc_dropout
    from corun_colabator.archs.prism_wrapper_arch import load_psar_module
    official = load_psar_module().PSAR()
    official.load_state_dict(torch.load(args.raw, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    official.to(device).eval()

    files = sorted(f for f in glob(osp.join(ROOT, 'Datasets/URHI/**/*'), recursive=True)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg')))
    files = files[::max(1, len(files) // 20)][:20]
    parity, drift, residual, t_mean = [], [], [], []
    with torch.no_grad():
        for f in files:
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(img.astype(np.float32) / 255.).permute(2, 0, 1)[None].to(device)
            x = x[..., :603, :603]  # not a multiple of 16, so padding is tested too
            h, w = x.shape[-2:]
            ref = official(F.pad(x, (0, -w % 16, 0, -h % 16), mode='reflect')).clamp(0, 1)[..., :h, :w]
            out = net(x)[0].clamp(0, 1)
            parity.append(psnr(ref, out))
            y = F.interpolate(x, size=(192, 192), mode='bilinear', align_corners=False)
            clean, t = net(y, finetune=True)
            enable_mc_dropout(net)
            mean = torch.stack([net(y, finetune=True)[0][0].clamp(0, 1) for _ in range(5)]).mean(0)
            disable_mc_dropout(net)
            drift.append(psnr(mean, clean[0].clamp(0, 1)))
            rec = clean[0].clamp(0, 1) * t[0] + 1 - t[0]
            residual.append(((rec - y) ** 2).mean().item())
            t_mean.append(t[0].mean().item())

        x = torch.rand(1, 3, 192, 192, device=device)
        net.train()
        a, b = net(x, finetune=True), net(x, finetune=True)
        student = torch.allclose(a[0][0], b[0][0], atol=1e-5)
        net.eval()
        enable_mc_dropout(net)
        c, d = net(x, finetune=True), net(x, finetune=True)
        disable_mc_dropout(net)
        teacher = not torch.allclose(c[0][0], d[0][0], atol=1e-5) and not torch.allclose(c[1][0], d[1][0], atol=1e-5)

    same = len(parity) > 0 and min(parity) > 50
    usable = len(drift) > 0 and float(np.mean(drift)) > 20
    print(f'{"PASS" if same else "FAIL"} parity with the official network on {len(parity)} images, '
          f'min PSNR {min(parity, default=float("nan")):.1f} dB (need > 50)')
    print(f'{"PASS" if usable else "FAIL"} dropout keeps the teacher close to its normal output, '
          f'mean PSNR {np.mean(drift):.1f} dB (need > 20)')
    print(f'{"PASS" if student else "FAIL"} two student passes are identical')
    print(f'{"PASS" if teacher else "FAIL"} two teacher passes differ in both J and T')
    print(f'INFO mean T {np.mean(t_mean):.3f}, reconstruction error with A = 1: {np.mean(residual):.4f} (gate at 0.05)')
    return 0 if same and usable and student and teacher else 1


if __name__ == '__main__':
    raise SystemExit(main())
