"""PASS/FAIL: the wrapper reproduces HazeFlow's official sampler, and dropout is teacher-only."""
import argparse
import os.path as osp
import sys
import types
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..', '..'))
sys.path[:0] = [osp.join(ROOT, 'scripts'), osp.join(ROOT, 'scripts', 'data')]
from convert_hazeflow_ckpt import safe_torch_load, strip  # noqa: E402
from lucid_nets import load_generator  # noqa: E402


def official_sampler(raw_ckpt, device):
    """HazeFlow's own model, EMA class and sampler, imported from its repository."""
    from corun_colabator.archs.hazeflow_wrapper_arch import HAZEFLOW_ROOT, hazeflow_config, op_stub
    sys.modules['op'] = op_stub()
    sys.path.insert(0, HAZEFLOW_ROOT)
    from models.ema import ExponentialMovingAverage
    from models.hazeflow import HazeFlow
    from reflow import RectifiedFlow
    from reflow.sampling import get_flow_sampler
    cfg = hazeflow_config()
    ckpt = safe_torch_load(raw_ckpt)
    model = HazeFlow(cfg)
    model.load_state_dict(strip(ckpt['model']), strict=True)
    ema = ExponentialMovingAverage(model.parameters(), decay=0.999999)
    ema.load_state_dict(ckpt['ema'])
    ema.copy_to(model.parameters())
    model.to(device).eval()
    flow = types.SimpleNamespace(cfg=cfg, eps=1e-3, T=1., sample_N=1, use_ode_sampler='asm_N_step')
    flow.model_forward_wrapper = types.MethodType(RectifiedFlow.model_forward_wrapper, flow)
    sampler = get_flow_sampler(flow, use_ode_sampler='asm_N_step', device=device)
    return lambda x: sampler(model, hazy=x)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True, help='official checkpoint')
    ap.add_argument('--converted', required=True)
    args = ap.parse_args()
    device = torch.device('cuda')
    net = load_generator('hazeflow', args.converted, device)
    official = official_sampler(args.raw, device)

    files = sorted(glob(osp.join(ROOT, 'third_party/HazeFlow/examples/*')))
    files = [f for f in files if cv2.imread(f) is not None][:20]
    psnrs = []
    for f in files:
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        s = min(1.0, 1024 / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img.astype(np.float32) / 255.).permute(2, 0, 1)[None].to(device)
        h, w = x.shape[-2:]
        with torch.no_grad():
            ref = official(F.pad(x, (0, (-w) % 128, 0, (-h) % 128), 'reflect'))[..., :h, :w]
            out = net(x)[0].clamp(0, 1)
        psnrs.append(-10 * torch.log10(((ref - out) ** 2).mean().clamp_min(1e-12)).item())
    parity = len(psnrs) > 0 and min(psnrs) > 50
    print(f'{"PASS" if parity else "FAIL"} parity with the official sampler on {len(psnrs)} images, '
          f'min PSNR {min(psnrs) if psnrs else float("nan"):.1f} dB (need > 50)')

    from corun_colabator.archs.corun_arch import disable_mc_dropout, enable_mc_dropout
    x = torch.rand(1, 3, 192, 192, device=device)
    with torch.no_grad():
        net.train()
        a, b = net(x, finetune=True), net(x, finetune=True)
        student = torch.allclose(a[0][0], b[0][0], atol=1e-5)
        net.eval()
        enable_mc_dropout(net)
        c, d = net(x, finetune=True), net(x, finetune=True)
        disable_mc_dropout(net)
        teacher = not torch.allclose(c[0][0], d[0][0], atol=1e-5) and not torch.allclose(c[1][0], d[1][0], atol=1e-5)
    print(f'{"PASS" if student else "FAIL"} two student passes are identical')
    print(f'{"PASS" if teacher else "FAIL"} two teacher passes differ in both J and T')
    return 0 if parity and student and teacher else 1


if __name__ == '__main__':
    raise SystemExit(main())
