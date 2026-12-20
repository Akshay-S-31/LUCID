"""PRISM's PSAR network as a drop-in generator for the LUCID Stage-2 loop.

PSAR (third_party/PRISM, used unmodified) unfolds the scattering model
I = J*T + A*(1 - T) into four stages and estimates J, T and a spatially varying
A. The wrapper returns exactly what CORUN returns, so the training loop does not
know which generator it is driving.

PSAR's own A is deliberately not handed to the loop. Its closed-form update
chooses A to explain the input with the network's own J and T, so a physics
check that used it would partly confirm itself.
"""
import importlib.util
import os.path as osp
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY

PRISM_ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', 'third_party', 'PRISM'))


def load_psar_module():
    """Import PRISM's network file by path; its package would need installing."""
    name = '_prism_psar_arch'
    if name not in sys.modules:
        path = osp.join(PRISM_ROOT, 'prism', 'archs', 'psar_arch.py')
        if not osp.isfile(path):
            raise FileNotFoundError(f'{path} is missing. Run: git submodule update --init third_party/PRISM')
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _bottleneck_dropout(module, inputs, output):
    return module.mc_dropout(output)


@ARCH_REGISTRY.register()
class PrismWrapper(nn.Module):
    """PSAR behind CORUN's interface.

    Args:
        mc_dropout_p (float): dropout rate on the bottleneck features of every
            refinement U-Net. PSAR has no dropout of its own. Placing it inside
            the networks that refine T and J gives both variance maps
            information. It is sampled only on the teacher, through
            enable_mc_dropout, and has no parameters, so official weights load
            strictly.
    """

    def __init__(self, depth=4, mc_dropout_p=0.1):
        super(PrismWrapper, self).__init__()
        self.net = load_psar_module().PSAR(depth=depth)
        for stage in self.net.stages:
            for unet in (stage.refine_transmission, stage.refine_radiance):
                unet.bottleneck.mc_dropout = nn.Dropout(mc_dropout_p)
                unet.bottleneck.register_forward_hook(_bottleneck_dropout)

    def train(self, mode=True):
        """Dropout stays off unless enable_mc_dropout switches it on.

        LUCID samples the teacher only, so net_g.train() must not make the
        student stochastic.
        """
        super(PrismWrapper, self).train(mode)
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.eval()
        return self

    def forward(self, img, debug=False, t_mode=False, finetune=False):
        if t_mode:
            raise NotImplementedError('t_mode is only used by CORUN pre-training.')
        h, w = img.shape[-2:]
        pad_h, pad_w = (-h) % 16, (-w) % 16  # the official inference padding
        x = img
        if pad_h or pad_w:
            x = F.pad(img, (0, pad_w, 0, pad_h), mode='reflect' if pad_h < h and pad_w < w else 'replicate')
        state = self.net(x, return_state=True)
        scene, t, a = (s[..., :h, :w] for s in state)
        # PSAR's T is unbounded; the loop receives it in the physical range.
        t = t.clamp(0.05, 0.999)

        if debug:
            recon = (scene * t + a * (1 - t)).clamp(0.0, 1.0)
            return [scene], [torch.cat([t, t], 3)], [torch.cat([scene, scene], 3)], [recon]
        if finetune:
            return [scene], [t]
        return [scene]
