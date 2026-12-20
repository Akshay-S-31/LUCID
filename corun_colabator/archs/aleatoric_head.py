"""Aleatoric uncertainty head (LUCID v2, E5).

Predicts how far the dehazed scene is expected to be from the truth because the
input itself has lost the information, e.g. where T -> 0. It is trained on
synthetic pairs only. The real-image ASM residual is not a usable target: with
T -> 0, J*T + A*(1 - T) is close to A whatever J is, so that residual is small
exactly where the information is gone.
"""
import torch
import torch.nn as nn


class AleatoricHead(nn.Module):
    """[hazy, J, T] (7 channels) -> s = log sigma^2 (1 channel)."""

    def __init__(self, width=32, s_min=-10.0, s_max=3.0):
        super(AleatoricHead, self).__init__()
        self.s_min, self.s_max = s_min, s_max
        self.body = nn.Sequential(
            nn.Conv2d(7, width, 3, 1, 1), nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, 1, 2, dilation=2), nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, 1, 4, dilation=4), nn.SiLU(inplace=True),
            nn.Conv2d(width, 1, 3, 1, 1))
        # Start near sigma^2 = 0.02, inside the clamp, so gradients flow at once.
        nn.init.zeros_(self.body[-1].weight)
        nn.init.constant_(self.body[-1].bias, -4.0)
        # Discard threshold, set once during training and saved with the head.
        self.register_buffer('tau_ale', torch.tensor(float('nan')))

    def forward(self, hazy, scene, transmission):
        # Detached here as well: this loss must never reach the generator.
        x = torch.cat([hazy.detach(), scene.detach(), transmission.detach()], dim=1)
        return self.body(x).clamp(self.s_min, self.s_max)


def beta_nll_loss(log_var, sq_err, beta=0.5):
    """beta-NLL: sg(sigma^(2*beta)) * (err^2 / (2*sigma^2) + log(sigma^2) / 2)."""
    var = log_var.exp()
    nll = sq_err.detach() / (2 * var) + 0.5 * log_var
    return (var.detach() ** beta * nll).mean()
