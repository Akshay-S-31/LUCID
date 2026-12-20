"""Convert official HazeFlow checkpoints to the BasicSR format LUCID loads.

HazeFlow stores its EMA weights as an unnamed list in parameter order. This
gives them their names back, and loads the result strictly before saving it.

    python scripts/data/convert_hazeflow_ckpt.py --src <folder> --dst pretrained_weights/hazeflow
"""
import argparse
import os
import os.path as osp
import pickle
import sys
import types

import torch

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..')))

_ALLOWED = {
    ('collections', 'OrderedDict'), ('torch._utils', '_rebuild_tensor_v2'),
    ('torch._utils', '_rebuild_parameter'), ('numpy', 'dtype'), ('numpy', 'ndarray'),
    ('numpy.core.multiarray', 'scalar'), ('numpy.core.multiarray', '_reconstruct'),
    ('numpy._core.multiarray', 'scalar'), ('numpy._core.multiarray', '_reconstruct'),
    ('_codecs', 'encode'), ('torch', 'Size'), ('torch', 'device')}


class _SafeUnpickler(pickle.Unpickler):
    """Downloaded file: refuse anything beyond tensors and plain containers."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED or (module in ('torch', 'torch.storage') and name.endswith('Storage')):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name} in a downloaded checkpoint')


def safe_torch_load(path):
    mod = types.ModuleType('safe_pickle')
    mod.Unpickler = _SafeUnpickler
    mod.load = lambda f, **kw: _SafeUnpickler(f, **kw).load()
    return torch.load(path, map_location='cpu', pickle_module=mod, weights_only=False)


def strip(state):
    return {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}


def convert(path, out):
    from lucid_nets import build_hazeflow
    ckpt = safe_torch_load(path)
    if not isinstance(ckpt, dict) or 'model' not in ckpt or 'ema' not in ckpt:
        print(f'SKIP {path}: not a HazeFlow training checkpoint')
        return False
    wrapper = build_hazeflow()
    raw = strip(ckpt['model'])
    wrapper.net.load_state_dict(raw, strict=True)

    named = [(n, p) for n, p in wrapper.net.named_parameters() if p.requires_grad]
    shadow = ckpt['ema']['shadow_params']
    if len(named) != len(shadow):
        raise RuntimeError(f'{path}: {len(shadow)} EMA tensors for {len(named)} parameters')
    ema = dict(raw)
    for (name, param), value in zip(named, shadow):
        if param.shape != value.shape:
            raise RuntimeError(f'{path}: EMA shape mismatch at {name}')
        ema[name] = value.detach().clone()
    params = {f'net.{k}': v for k, v in raw.items()}
    params_ema = {f'net.{k}': v for k, v in ema.items()}
    wrapper.load_state_dict(params_ema, strict=True)
    torch.save({'params': params, 'params_ema': params_ema}, out + '.tmp')
    os.replace(out + '.tmp', out)  # an interrupted save must not look finished
    count = sum(p.numel() for p in wrapper.parameters())
    print(f'OK {path} (step {ckpt.get("step")}, {count / 1e6:.1f}M parameters) -> {out}')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    files = sorted(osp.join(r, f) for r, _, fs in os.walk(args.src) for f in fs
                   if f.endswith(('.pth', '.pt', '.ckpt')))
    print('checkpoints found:', files or 'none')
    for path in files:
        stem = osp.splitext(osp.basename(path))[0].lower()
        kind = ('pretrained' if 'pretrain' in stem else 'reflow' if 'reflow' in stem
                else 'published' if stem == 'hazeflow' or 'distill' in stem else stem)
        convert(path, osp.join(args.dst, f'{kind}.pth'))
    return 0 if osp.isfile(osp.join(args.dst, 'pretrained.pth')) else 3


if __name__ == '__main__':
    raise SystemExit(main())
