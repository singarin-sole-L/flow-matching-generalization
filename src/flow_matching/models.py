import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 64, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(0, half, device=t.device).float()
            / half
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

        return emb


class VelocityFieldMLP(nn.Module):
    def __init__(self, x_dim: int = 2, t_dim: int = 64, hidden: int = 1024, depth: int = 6):
        super().__init__()
        self.t_embed = SinusoidalTimeEmbedding(t_dim)

        layers = []
        in_dim = x_dim + t_dim

        for _ in range(depth - 1):
            layers += [nn.Linear(in_dim, hidden), nn.SiLU()]
            in_dim = hidden

        layers += [nn.Linear(in_dim, x_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        time_features = self.t_embed(t)
        return self.net(torch.cat([x, time_features], dim=-1))
