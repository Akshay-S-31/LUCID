"""Per-image airlight estimation (LUCID v2, E1)."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def estimate_airlight(img, patch=15, top_frac=0.001, a_min=0.2, a_max=1.0):
    """Estimate the airlight A of the scattering model I = J*T + A*(1 - T).

    The dark channel of a haze-free patch is close to zero, so where it is
    brightest the image is almost pure airlight (T -> 0, I -> A). The colour is
    averaged over the top `top_frac` of those pixels.

    Args:
        img (Tensor): hazy RGB images in [0, 1], [B, 3, H, W].

    Returns:
        Tensor: airlight per image and channel, [B, 3, 1, 1].
    """
    x = img.detach().clamp(0, 1)
    b, c, h, w = x.shape
    dark = x.min(dim=1, keepdim=True).values
    dark = -F.max_pool2d(-dark, kernel_size=patch, stride=1, padding=patch // 2)
    k = max(1, int(h * w * top_frac))
    idx = dark.flatten(1).topk(k, dim=1).indices
    a = x.flatten(2).gather(2, idx.unsqueeze(1).expand(-1, c, -1)).mean(dim=2)
    return a.clamp(a_min, a_max).view(b, c, 1, 1)
