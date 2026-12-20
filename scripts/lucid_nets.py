"""Build and load any of the generators without the full training package."""
import os.path as osp
import sys
import types

import torch

ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..'))


def _light_packages():
    """Skip corun_colabator's __init__ files, which import the whole pipeline."""
    for path in (ROOT, osp.join(ROOT, 'basicsr_modified')):
        if path not in sys.path:
            sys.path.insert(0, path)
    for name in ('corun_colabator', 'corun_colabator.archs'):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [osp.join(ROOT, *name.split('.'))]
            sys.modules[name] = pkg


def build_hazeflow(mc_dropout_p=0.15):
    _light_packages()
    from corun_colabator.archs.hazeflow_wrapper_arch import HazeFlowWrapper
    return HazeFlowWrapper(mc_dropout_p=mc_dropout_p)


def build_prism():
    _light_packages()
    from corun_colabator.archs.prism_wrapper_arch import PrismWrapper
    return PrismWrapper()


def build_corun():
    _light_packages()
    from corun_colabator.archs.corun_arch import CORUN
    return CORUN(depth=4)


def load_generator(kind, weights, device):
    """Strictly load `params_ema` into an eval-mode generator."""
    net = {'hazeflow': build_hazeflow, 'prism': build_prism, 'corun': build_corun}[kind]()
    ckpt = torch.load(weights, map_location='cpu', weights_only=True)
    net.load_state_dict(ckpt['params_ema'], strict=True)
    if kind == 'hazeflow':
        net.official_padding = True
    return net.to(device).eval()
