"""CPU tests for the LUCID v2 modules, on tiny synthetic tensors.

Run with pytest, or directly: python tests/test_lucid_v2.py
"""
import importlib.util
import os.path as osp

import torch

ROOT = osp.join(osp.dirname(osp.abspath(__file__)), '..', 'corun_colabator')


def _load(rel):
    spec = importlib.util.spec_from_file_location(osp.basename(rel)[:-3] + '_under_test', osp.join(ROOT, rel))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


airlight = _load('utils/airlight.py')
bank = _load('archs/memory_bank.py')
head = _load('archs/aleatoric_head.py')
router = _load('archs/quadtree_router.py')


def test_airlight_matches_truth():
    torch.manual_seed(0)
    errors = []
    for _ in range(16):
        a = 0.4 + 0.55 * torch.rand(1) + 0.05 * (torch.rand(1, 3, 1, 1) - 0.5)
        t = torch.linspace(1.0, 0.02, 96).view(1, 1, 96, 1).expand(1, 1, 96, 96)
        img = torch.rand(1, 3, 96, 96) * t + a * (1 - t)
        errors.append((airlight.estimate_airlight(img) - a).abs().mean())
    assert torch.stack(errors).mean() < 0.05


def _visit(b, value, mask, score=0.5):
    img = torch.full((1, 3, 8, 8), value)
    return b(['x.png'], img, img[:, :1], torch.tensor([score]), torch.tensor([score]), 'cpu', mask)


def test_region_pool():
    torch.manual_seed(0)
    b = bank.Memory_bank(mode='region')
    old = torch.rand(1, 1, 8, 8)
    _visit(b, 0.2, old)
    for step in range(5):
        new = torch.rand(1, 1, 8, 8)
        before = b.get('x.png')[0].clone()
        label, trans, _, _, mask = _visit(b, 0.3 + 0.1 * step, new)
        take = new > old
        assert torch.equal(mask, torch.maximum(old, new))
        assert torch.equal(label[0], torch.where(take[0], torch.tensor(0.3 + 0.1 * step), before))
        assert torch.equal(trans[0], label[0, :1])
        old = mask


def test_colabator_pool_unchanged():
    b = bank.Memory_bank()
    m1, m2 = torch.full((1, 1, 8, 8), 0.9), torch.full((1, 1, 8, 8), 0.1)
    _visit(b, 0.2, m1, score=0.5)
    label, _, _, _, mask = _visit(b, 0.4, m2, score=0.4)
    assert torch.all(label == 0.2) and torch.equal(mask, m1)
    label, _, _, _, mask = _visit(b, 0.6, m2, score=0.6)
    assert torch.all(label == 0.6) and torch.equal(mask, m2)


def test_aleatoric_loss_spares_generator():
    gen, net = torch.nn.Conv2d(3, 4, 3, 1, 1), head.AleatoricHead()
    x, gt = torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
    out = gen(x)
    j, t = out[:, :3], out[:, 3:].sigmoid()
    err = ((gt - j) ** 2).mean(1, keepdim=True)
    head.beta_nll_loss(net(x, j, t), err).backward()
    assert all(p.grad is None for p in gen.parameters())
    assert net.body[-1].weight.grad.abs().sum() > 0


def test_router_discard():
    r = router.QuadtreeRouter(scorer=lambda crops: torch.ones(crops.shape[0]))
    img, u = torch.rand(1, 3, 64, 128), torch.zeros(1, 1, 64, 128)
    ale = torch.zeros(1, 1, 64, 128)
    ale[..., 64:] = 1.0
    assert torch.all(r(img, u) == 1)
    assert torch.all(r(img, u, ale, None) == 1)
    mask = r(img, u, ale, 0.5)
    assert torch.all(mask[..., :64] == 1) and torch.all(mask[..., 64:] == 0)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name)
