import torch


@torch.no_grad()
def euler_sampler(velocity_fn, n_samples: int = 4096, n_steps: int = 550, eps: float = 1e-4, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.randn(n_samples, 2, device=device)
    dt = (1.0 - eps) / n_steps

    for k in range(n_steps):
        t = torch.full((x.shape[0],), k * dt, device=device)
        x = x + dt * velocity_fn(x, t)

    return x


@torch.no_grad()
def sample_from_model(model, n_samples: int = 4096, n_steps: int = 550, eps: float = 1e-4):
    model.eval()
    return euler_sampler(
        lambda x, t: model(x, t),
        n_samples=n_samples,
        n_steps=n_steps,
        eps=eps,
        device=next(model.parameters()).device,
    )
