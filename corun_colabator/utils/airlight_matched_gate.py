"""ASM gate for per-image airlight with LUCID's strictness (E1, matched-gate version).

The ASM gate keeps a block when the teacher's prediction re-explains the hazy input,
i.e. when J*T + A*(1 - T) reproduces I with a block MSE below tau_ASM. tau_ASM = 0.05
was chosen with A fixed at 1. With A fitted to each image (E1), the same prediction
reproduces I far more easily, so the same tau passes ~90% of pseudo-label pixels
instead of ~57%: the gate stops filtering, and that, not the airlight itself, is
what the first E1 runs measured.

This version keeps the estimated airlight for the reconstruction but gives the gate a
per-image threshold: it keeps exactly as many blocks as the A = 1 gate would keep in
that image, and chooses them by the error under the estimated airlight. The number
of accepted pseudo-label blocks stays LUCID's; only which blocks pass changes.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def matched_gate_error(err_est, err_ref, tau, block):
    """Error map that makes the gate `block_mean < tau` keep the matched blocks.

    Args:
        err_est (Tensor): per-pixel reconstruction error with the estimated
            airlight, [B, 1, H, W].
        err_ref (Tensor): the same with A = 1 (the LUCID gate), [B, 1, H, W].
        tau (float): tau_ASM.
        block (int): gate block size; H and W must be multiples of it.

    Returns:
        (Tensor, Tensor, Tensor): the map [B, 1, H, W], constant per block, 0 in
        kept blocks and 1 in rejected ones (above any tau < 1); the fraction of
        blocks the A = 1 gate keeps per image [B]; and the fraction the
        estimated-airlight error alone would keep at tau [B].
    """
    est = F.avg_pool2d(err_est.float(), block)  # [B, 1, nH, nW], the gate's block means
    ref = F.avg_pool2d(err_ref.float(), block)
    b, _, nh, nw = est.shape
    est, ref = est.flatten(1), ref.flatten(1)
    keep_n = (ref < tau).sum(dim=1, keepdim=True)  # blocks the A = 1 gate keeps
    order = torch.sort(est, dim=1, stable=True).indices  # lowest error under the estimated airlight first
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(est.shape[1], device=est.device).expand(b, -1))
    keep = rank < keep_n
    out = (~keep).float().view(b, 1, nh, nw)
    out = out.repeat_interleave(block, dim=2).repeat_interleave(block, dim=3)
    return out, keep_n.squeeze(1).float() / est.shape[1], (est < tau).float().mean(dim=1)
