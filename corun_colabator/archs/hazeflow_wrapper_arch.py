"""HazeFlow as a drop-in generator for the LUCID Stage-2 loop.

HazeFlow (third_party/HazeFlow, used unmodified) predicts a velocity v and a
refined transmission T from a hazy image I and a dark-channel estimate of T.
One Euler step along the ASM trajectory gives the scene:

    J = I + (1 - T) * v,        v = J - A

The wrapper returns exactly what CORUN returns, so the training loop does not
know which generator it is driving.
"""
import importlib
import importlib.util
import os.path as osp
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY

HAZEFLOW_ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', 'third_party', 'HazeFlow'))
_PKG = '_hazeflow_models'

# The official sampler halves anything larger than this before the network.
MAX_PIXELS = 1600 * 1600


def _fir_unavailable(*args, **kwargs):
    raise RuntimeError('upfirdn2d is only needed when model.fir is true, which HazeFlow does not use.')


def op_stub():
    """Stand-in for HazeFlow's `op` package.

    The real one compiles CUDA extensions at import time, but is only called
    when model.fir is true, and the released configuration sets it to false.
    """
    stub = types.ModuleType('op')
    stub.upfirdn2d = _fir_unavailable
    return stub


def load_hazeflow_class():
    """Import HazeFlow's network under a private package name.

    Its top-level packages are called `models` and `op`, which would collide
    with this repository's own modules.
    """
    if f'{_PKG}.hazeflow' in sys.modules:
        return sys.modules[f'{_PKG}.hazeflow'].HazeFlow
    models_dir = osp.join(HAZEFLOW_ROOT, 'models')
    if not osp.isfile(osp.join(models_dir, 'hazeflow.py')):
        raise FileNotFoundError(f'{models_dir} is empty. Run: git submodule update --init third_party/HazeFlow')

    pkg = types.ModuleType(_PKG)
    pkg.__path__ = [models_dir]
    sys.modules[_PKG] = pkg
    previous = sys.modules.get('op')
    sys.modules['op'] = op_stub()
    try:
        module = importlib.import_module(f'{_PKG}.hazeflow')
    finally:
        if previous is None:
            sys.modules.pop('op', None)
        else:
            sys.modules['op'] = previous
    return module.HazeFlow


def load_dcp():
    """HazeFlow's own dark-channel transmission estimate, loaded by path."""
    name = '_hazeflow_reflow_utils'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, osp.join(HAZEFLOW_ROOT, 'reflow', 'utils.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name].get_dcp_t


def hazeflow_config(dropout=0.15):
    """The released configuration (configs/rectified_flow/cifar10_rf_gaussian.py)."""
    ns = types.SimpleNamespace
    return ns(
        training=ns(continuous=True),
        data=ns(image_size=256, num_channels=3, centered=True),
        flow=ns(refine_t=True, consistency='', eps=1e-3),
        model=ns(
            name='hazeflow', sigma_min=0.01, sigma_max=50, num_scales=1000,
            scale_by_sigma=False, dropout=dropout, normalization='GroupNorm',
            nonlinearity='swish', nf=128, ch_mult=(1, 1, 2, 2, 2, 2, 2),
            num_res_blocks=2, attn_resolutions=(16,), resamp_with_conv=True,
            conditional=False, img_conditional=True, fir=False,
            fir_kernel=[1, 3, 3, 1], skip_rescale=True, resblock_type='biggan',
            progressive='none', progressive_input='none',
            progressive_combine='sum', attention_type='ddpm', init_scale=0.,
            embedding_type='img', fourier_scale=16, conv_size=3))


@ARCH_REGISTRY.register()
class HazeFlowWrapper(nn.Module):
    """HazeFlow behind CORUN's interface.

    Args:
        mc_dropout_p (float): rate of HazeFlow's built-in residual-block
            dropout. 0.15 is the rate it was pretrained with. It is sampled only
            on the teacher, through enable_mc_dropout. Dropout inside the
            network, unlike dropout on the output image, perturbs J and T
            alike, so both variance maps carry information.
        dcp_a1 (bool): compute the initial transmission with A = 1 instead of
            the dark-channel airlight. The official sampler uses the latter.
    """

    def __init__(self, mc_dropout_p=0.15, dcp_a1=False):
        super(HazeFlowWrapper, self).__init__()
        self.net = load_hazeflow_class()(hazeflow_config(mc_dropout_p))
        self.dcp_a1 = dcp_a1
        # True pads to 128 like the official inference script. Training crops are
        # multiples of 64, which is all the U-Net needs, so they stay unpadded.
        self.official_padding = False

    def train(self, mode=True):
        """Dropout stays off unless enable_mc_dropout switches it on.

        LUCID samples the teacher only, so net_g.train() must not make the
        student stochastic.
        """
        super(HazeFlowWrapper, self).train(mode)
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.eval()
        return self

    @torch.no_grad()
    def initial_transmission(self, img):
        get_dcp_t = load_dcp()
        # HazeFlow converts to uint8 internally, where values above 1 would wrap.
        arrays = img.detach().float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        out = []
        for arr in arrays:
            with np.errstate(divide='ignore', invalid='ignore'):
                t = get_dcp_t(np.ascontiguousarray(arr), A1=self.dcp_a1)
            # An all-black image gives A = 0 and a 0/0 here.
            t = np.nan_to_num(t, nan=1.0, posinf=1.0, neginf=0.0)
            out.append(np.clip(t, -0.5, 1.5).astype(np.float32))
        return torch.from_numpy(np.stack(out)).unsqueeze(1).to(img.device)

    def _pad(self, img):
        h, w = img.shape[-2:]
        loose = not self.official_padding and h % 64 == 0 and w % 64 == 0 and h * w <= MAX_PIXELS
        multiple = 64 if loose else 128
        pad_h, pad_w = (-h) % multiple, (-w) % multiple
        if pad_h == 0 and pad_w == 0:
            return img
        mode = 'reflect' if pad_h < h and pad_w < w else 'replicate'
        return F.pad(img, (0, pad_w, 0, pad_h), mode=mode)

    def forward(self, img, debug=False, t_mode=False, finetune=False):
        if t_mode:
            raise NotImplementedError('t_mode is only used by CORUN pre-training.')
        h, w = img.shape[-2:]
        x = self._pad(img)
        full = x.shape[-2:]
        halve = not torch.is_grad_enabled() and full[0] * full[1] > MAX_PIXELS
        if halve:
            x = F.interpolate(x, size=(full[0] // 2, full[1] // 2), mode='bilinear', align_corners=True)

        t_init = self.initial_transmission(x)
        velocity, t = self.net(x=x, time_cond=t_init * 999, use_skip=True, use_refine=True)
        scene = x + velocity * (1 - t)

        if halve:
            scene = F.interpolate(scene, size=full, mode='bilinear', align_corners=True)
            t = F.interpolate(t, size=full, mode='bilinear', align_corners=True)
            t_init = F.interpolate(t_init, size=full, mode='bilinear', align_corners=True)
        scene, t, t_init = scene[..., :h, :w], t[..., :h, :w], t_init[..., :h, :w]
        # The network's T is unbounded. J above uses it as is, matching the
        # official sampler; the loop receives it in CORUN's range.
        t = t.clamp(0.05, 0.999)

        if debug:
            recon = (scene * t + (1 - t)).clamp(0.0, 1.0)
            return [scene], [torch.cat([t_init, t], 3)], [torch.cat([scene, scene], 3)], [recon]
        if finetune:
            return [scene], [t]
        return [scene]
