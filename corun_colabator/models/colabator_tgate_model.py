"""Stage-2 model with the transmission-aware ASM gate (model_type: Colabator_by_Depth_TGate).

Identical to Colabator_by_Depth (LUCID, A = 1) except for which blocks the gate keeps.
It keeps as many blocks per image as LUCID's gate does at tau_ASM, chosen by the ASM
error in clean-image space, |r / T|^2 (corun_colabator/utils/transmission_aware_gate.py),
instead of the hazy-image error |r|^2, which is most lenient where haze is densest.
Keeping the count fixed means the run tests which pseudo-labels the gate trusts, not how
many, the same design as the matched-gate E1 run.
"""
import torch
import torch.nn.functional as F
from basicsr.utils.registry import MODEL_REGISTRY

from corun_colabator.models.colabator_by_depth_model import Colabator_by_Depth
from corun_colabator.utils.airlight_matched_gate import matched_gate_error
from corun_colabator.utils.transmission_aware_gate import j_space_error


@MODEL_REGISTRY.register()
class Colabator_by_Depth_TGate(Colabator_by_Depth):

    def __init__(self, opt):
        super().__init__(opt)
        if self.opt['colabator'].get('use_airlight_est', False):
            raise ValueError('Colabator_by_Depth_TGate assumes A = 1: use_airlight_est must be false')
        self._tgate_sums = [0.0, 0.0, 0.0, 0]

    def labal_selection(self, teacher_transmission, teacher, joint_uncertainty_map=None, phys_error=None,
                        aleatoric=None, tau_ale=None):
        if phys_error is not None:
            with torch.no_grad():
                err_j = j_space_error(teacher, teacher_transmission, self.real)
                new_map, pass_ref, pass_j_fixed = matched_gate_error(
                    err_j, phys_error, self.tau_asm, self.block_size)
                lucid_keep = F.avg_pool2d(phys_error.float(), self.block_size).flatten(1) < self.tau_asm
                new_keep = F.avg_pool2d(new_map, self.block_size).flatten(1) < self.tau_asm
                same = (lucid_keep & new_keep).sum().float() / lucid_keep.sum().clamp(min=1)
                self._tgate_now = (pass_ref.mean().item(), same.item(), pass_j_fixed.mean().item())
                phys_error = new_map
        return super().labal_selection(teacher_transmission, teacher, joint_uncertainty_map, phys_error,
                                       aleatoric, tau_ale)

    def optimize_parameters(self, current_iter, log_vars=None):
        super().optimize_parameters(current_iter, log_vars)
        if hasattr(self, '_tgate_now'):
            s = self._tgate_sums
            for i, v in enumerate(self._tgate_now):
                s[i] += v
            s[3] += 1
            # gate_pass_tgate: blocks kept (= LUCID's share at tau_ASM).
            # gate_same_as_lucid: share of LUCID's kept blocks this gate also keeps;
            #   near 1 would mean the change makes no difference.
            # gate_pass_jspace_fixed: what a fixed tau_ASM on the clean-image error would keep.
            self.log_dict['gate_pass_tgate_avg'] = s[0] / s[3]
            self.log_dict['gate_same_as_lucid_avg'] = s[1] / s[3]
            self.log_dict['gate_pass_jspace_fixed_avg'] = s[2] / s[3]
