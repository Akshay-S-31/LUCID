"""CPU tests for the transmission-aware ASM error, on tiny synthetic tensors.

Run with pytest, or directly: python tests/test_transmission_aware_gate.py
"""
import importlib.util
import os.path as osp

import torch

PATH = osp.join(osp.dirname(osp.abspath(__file__)), '..', 'corun_colabator', 'utils', 'transmission_aware_gate.py')
spec = importlib.util.spec_from_file_location('transmission_aware_gate_under_test', PATH)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def _hazy(j, t):
    return j * t + (1 - t)  # the ASM with A = 1


def test_correct_teacher_gives_zero():
    torch.manual_seed(0)
    j, t = torch.rand(2, 3, 8, 8), 0.1 + 0.9 * torch.rand(2, 1, 8, 8)
    assert gate.j_space_error(j, t, _hazy(j, t)).abs().max() < 1e-10


def test_error_is_the_clean_image_error_whatever_the_haze():
    torch.manual_seed(1)
    j_true, dj = torch.rand(1, 3, 8, 8) * 0.5, 0.2
    for t_val in (0.9, 0.3, 0.06):
        t = torch.full((1, 1, 8, 8), t_val)
        err = gate.j_space_error(j_true + dj, t, _hazy(j_true, t))
        assert torch.allclose(err, torch.full_like(err, dj ** 2), atol=1e-6)
        # the plain ASM error shrinks with T: it is (T * dJ)^2
        plain = torch.mean((_hazy(j_true + dj, t) - _hazy(j_true, t)) ** 2, dim=1, keepdim=True)
        assert torch.allclose(plain, torch.full_like(plain, (t_val * dj) ** 2), atol=1e-6)


def test_transmission_floor():
    j, hazy = torch.ones(1, 3, 4, 4), torch.zeros(1, 3, 4, 4)
    err = gate.j_space_error(j, torch.zeros(1, 1, 4, 4), hazy)  # T = 0 is clamped to 0.05
    assert torch.isfinite(err).all()
    assert torch.allclose(err, torch.full_like(err, (1 / 0.05) ** 2))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name)
