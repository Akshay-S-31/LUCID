"""Stage-2 model for E1 with the matched ASM gate (model_type: Colabator_by_Depth_E1Matched).

Identical to Colabator_by_Depth, including the estimated airlight in every ASM
reconstruction, except for the gate: it keeps as many blocks per image as the A = 1
gate of LUCID would, chosen by the error under the estimated airlight
(see corun_colabator/utils/airlight_matched_gate.py). The first E1 version stays in
Colabator_by_Depth with use_airlight_est: true.
"""
import torch
from basicsr.utils.registry import MODEL_REGISTRY

from corun_colabator.models.colabator_by_depth_model import Colabator_by_Depth
from corun_colabator.utils.airlight_matched_gate import matched_gate_error


@MODEL_REGISTRY.register()
class Colabator_by_Depth_E1Matched(Colabator_by_Depth):

    def __init__(self, opt):
        super().__init__(opt)
        if not self.opt['colabator'].get('use_airlight_est', False):
            raise ValueError('Colabator_by_Depth_E1Matched needs colabator.use_airlight_est: true')
        self._gate_sums = [0.0, 0.0, 0]

    def labal_selection(self, teacher_transmission, teacher, joint_uncertainty_map=None, phys_error=None,
                        aleatoric=None, tau_ale=None):
        if phys_error is not None:
            with torch.no_grad():
                # The LUCID reference: the teacher's own ASM reconstruction with A = 1,
                # i.e. the haze is assumed to scatter white light.
                t = teacher_transmission.detach()
                recon_ref = teacher.detach() * t + (1 - t)
                err_ref = torch.mean((recon_ref - self.real) ** 2, dim=1, keepdim=True)
                phys_error, pass_ref, pass_fixed = matched_gate_error(
                    phys_error, err_ref, self.tau_asm, self.block_size)
                self._gate_pass_ref = pass_ref.mean().item()
                self._gate_pass_fixed = pass_fixed.mean().item()
        return super().labal_selection(teacher_transmission, teacher, joint_uncertainty_map, phys_error,
                                       aleatoric, tau_ale)

    def optimize_parameters(self, current_iter, log_vars=None):
        super().optimize_parameters(current_iter, log_vars)
        if hasattr(self, '_gate_pass_ref'):
            s = self._gate_sums
            s[0] += self._gate_pass_ref
            s[1] += self._gate_pass_fixed
            s[2] += 1
            # gate_pass_matched: blocks this gate keeps (= the A = 1 gate's share).
            # gate_pass_e1_fixed: what the first E1 version would have kept at tau_ASM.
            self.log_dict['gate_pass_matched'] = self._gate_pass_ref
            self.log_dict['gate_pass_matched_avg'] = s[0] / s[2]
            self.log_dict['gate_pass_e1_fixed'] = self._gate_pass_fixed
            self.log_dict['gate_pass_e1_fixed_avg'] = s[1] / s[2]
