"""CPU tests for the matched ASM gate, on tiny synthetic tensors.

Run with pytest, or directly: python tests/test_e1_matched_gate.py
"""
import importlib.util
import os.path as osp

import torch
import torch.nn.functional as F

PATH = osp.join(osp.dirname(osp.abspath(__file__)), '..', 'corun_colabator', 'utils', 'airlight_matched_gate.py')
spec = importlib.util.spec_from_file_location('airlight_matched_gate_under_test', PATH)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

TAU, BLOCK = 0.05, 8


def _kept(out):
    """What the model's gate does with the map: block mean below tau."""
    return F.avg_pool2d(out, BLOCK).flatten(1) < TAU


def test_same_error_gives_the_lucid_gate():
    torch.manual_seed(0)
    err = torch.rand(2, 1, 32, 48) * 0.1
    out, pass_ref, pass_fixed = gate.matched_gate_error(err, err, TAU, BLOCK)
    assert torch.equal(_kept(out), F.avg_pool2d(err, BLOCK).flatten(1) < TAU)
    assert torch.allclose(pass_ref, pass_fixed)


def test_keeps_the_reference_count_per_image():
    torch.manual_seed(1)
    ref = torch.rand(3, 1, 32, 32) * 0.1
    est = torch.rand(3, 1, 32, 32) * 0.02  # all below tau: the first E1 gate keeps everything
    out, pass_ref, pass_fixed = gate.matched_gate_error(est, ref, TAU, BLOCK)
    n_ref = (F.avg_pool2d(ref, BLOCK).flatten(1) < TAU).sum(1)
    assert torch.equal(_kept(out).sum(1), n_ref)
    assert torch.allclose(pass_fixed, torch.ones(3))
    assert torch.allclose(pass_ref, n_ref.float() / 16)


def test_keeps_the_lowest_estimated_error_blocks():
    torch.manual_seed(2)
    ref = torch.rand(1, 1, 32, 32) * 0.1
    est = torch.rand(1, 1, 32, 32)
    kept = _kept(gate.matched_gate_error(est, ref, TAU, BLOCK)[0])[0]
    blocks = F.avg_pool2d(est, BLOCK).flatten()
    if kept.any() and (~kept).any():
        assert blocks[kept].max() <= blocks[~kept].min()


def test_map_is_block_constant_and_detached():
    est = torch.rand(1, 1, 16, 16, requires_grad=True)
    out = gate.matched_gate_error(est, torch.rand(1, 1, 16, 16) * 0.1, TAU, BLOCK)[0]
    assert not out.requires_grad
    assert set(out.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(F.max_pool2d(out, BLOCK), -F.max_pool2d(-out, BLOCK))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name)
