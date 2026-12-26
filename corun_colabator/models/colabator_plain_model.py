"""Stage-2 model without LUCID (model_type: Colabator_by_Depth_Plain): the fine-tuning control.

The same training as Colabator_by_Depth (data, losses, EMA teacher, image-level label
pool, Colabator's MUSIQ + DA-CLIP weighting of the pseudo-labels), with LUCID's parts
off: one deterministic teacher pass instead of MC Dropout (mc_K: 1), no ASM gate and
no quadtree router (use_quadtree: false). Every pseudo-label pixel keeps its Colabator
weight, so mask retention is 1.0 by design.

It answers how much of LUCID-on-PRISM's change comes from LUCID and how much from
10k more iterations of fine-tuning on the same data.
"""
from basicsr.utils.registry import MODEL_REGISTRY

from corun_colabator.models.colabator_by_depth_model import Colabator_by_Depth


@MODEL_REGISTRY.register()
class Colabator_by_Depth_Plain(Colabator_by_Depth):

    def __init__(self, opt):
        super().__init__(opt)
        cfg = self.opt['colabator']
        if int(cfg.get('mc_K', 5)) != 1 or cfg.get('use_quadtree', True):
            raise ValueError('Colabator_by_Depth_Plain needs colabator.mc_K: 1 and use_quadtree: false')
        for flag in ('use_airlight_est', 'use_aleatoric'):
            if cfg.get(flag, False):
                raise ValueError(f'Colabator_by_Depth_Plain is the control without LUCID: {flag} must be false')
        if cfg.get('memory_bank_mode', 'colabator') != 'colabator':
            raise ValueError('Colabator_by_Depth_Plain uses the Colabator label pool')

    def labal_selection(self, teacher_transmission, teacher, joint_uncertainty_map=None, phys_error=None,
                        aleatoric=None, tau_ale=None):
        # No uncertainty map and no physical error: the stock Colabator weighting branch.
        return super().labal_selection(teacher_transmission, teacher)
