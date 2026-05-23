import torch
from .sampling import euler_sampler


@torch.no_grad()
def efm_velocity_closed_form(x: torch.Tensor, t: torch.Tensor, x_train: torch.Tensor, eps: float = 1e-3):
    one_minus_t = torch.clamp(1.0 - t, min=eps)
    sigma2 = one_minus_t ** 2

    mu = t[:, None, None] * x_train[None, :, :]
    diff = x[:, None, :] - mu
    dist2 = (diff ** 2).sum(dim=-1)

    logw = -dist2 / (2.0 * sigma2[:, None])
    logw = logw - logw.max(dim=1, keepdim=True).values
    weights = torch.softmax(logw, dim=1)

    x_bar = (weights[:, :, None] * x_train[None, :, :]).sum(dim=1)
    return (x_bar - x) / one_minus_t[:, None]


@torch.no_grad()
def sample_from_efm(x_train: torch.Tensor, n_samples: int = 4096, n_steps: int = 1400, eps: float = 1e-3):
    def velocity(x, t):
        return efm_velocity_closed_form(x, t, x_train, eps=eps)

    return euler_sampler(
        velocity,
        n_samples=n_samples,
        n_steps=n_steps,
        eps=eps,
        device=x_train.device,
    )
