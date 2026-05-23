import torch


def cfm_batch_conical(x_train: torch.Tensor, batch_size: int, eps: float = 1e-4):
    idx = torch.randint(0, x_train.shape[0], (batch_size,), device=x_train.device)
    x1 = x_train[idx]

    t = torch.rand(batch_size, device=x_train.device) * (1.0 - eps)
    noise = torch.randn(batch_size, 2, device=x_train.device)

    x = t[:, None] * x1 + (1.0 - t)[:, None] * noise
    u_cond = (x1 - x) / (1.0 - t)[:, None]

    return x, t, u_cond
