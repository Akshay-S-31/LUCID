"""Transmission-aware ASM error for the gate (extra modification, after the final set).

The ASM gate measures how well the teacher re-explains the hazy input:
    r = J*T + A*(1 - T) - I.
If the teacher's T and A are right and only J is off by dJ, then r = T * dJ: an error in
the clean image reaches the hazy image attenuated by the transmission. Where haze is
dense (T -> 0.05), I is almost pure airlight whatever J is, so a hallucinated J leaves
r tiny and passes the gate easily. That is where pseudo-labels are least trustworthy and
the gate is most lenient.

Dividing r by T moves the error back to clean-image space (dJ = r / T), so a block is
judged by how wrong its scene radiance is, whatever the haze density. A = 1 as in LUCID.
"""
import torch


@torch.no_grad()
def j_space_error(j, t, hazy, t_min=0.05):
    """Per-pixel ASM error in clean-image space, ((J*T + (1 - T) - I) / T)^2.

    Args:
        j (Tensor): teacher scene radiance J, [B, 3, H, W].
        t (Tensor): teacher transmission T, [B, 1 or 3, H, W]; clamped below at
            t_min, the floor the generator wrapper uses.
        hazy (Tensor): observed hazy image I, [B, 3, H, W].

    Returns:
        Tensor: [B, 1, H, W], mean over the colour channels.
    """
    t = t.detach().clamp(min=t_min)
    r = j.detach() * t + (1 - t) - hazy
    return torch.mean((r / t) ** 2, dim=1, keepdim=True)
