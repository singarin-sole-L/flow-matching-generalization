import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .paths import cfm_batch_conical
from .models import VelocityFieldMLP


def train_cfm(
    model,
    x_train,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 0.0,
    smoothness_lambda: float = 0.0,
    log_every: int = 500,
):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []

    for step in tqdm(range(1, steps + 1)):
        x, t, u = cfm_batch_conical(x_train, batch_size)
        x.requires_grad_(smoothness_lambda > 0)

        prediction = model(x, t)
        loss = F.mse_loss(prediction, u)

        if smoothness_lambda > 0:
            random_probe = torch.randn_like(prediction)
            scalar = (prediction * random_probe).sum()
            grad = torch.autograd.grad(scalar, x, create_graph=True)[0]
            smooth_penalty = (grad.pow(2).sum(dim=-1)).mean()
            loss = loss + smoothness_lambda * smooth_penalty

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))

        if log_every and step % log_every == 0:
            avg = sum(losses[-log_every:]) / log_every
            tqdm.write(f"step {step:5d} | loss {avg:.4f}")

    return losses


def bootstrap_dataset(x_train, fraction: float):
    n = x_train.shape[0]
    m = max(2, int(fraction * n))
    idx = torch.randint(0, n, (m,), device=x_train.device)
    return x_train[idx]


@torch.no_grad()
def ensemble_mean_velocity(x, t, models):
    velocities = torch.stack([model(x, t) for model in models], dim=0)
    return velocities.mean(dim=0)


def train_bootstrap_ensemble(config, x_train, device):
    models = []

    for k in range(config.ensemble_size):
        x_bootstrap = bootstrap_dataset(x_train, config.bootstrap_fraction)
        model = VelocityFieldMLP(hidden=config.hidden, depth=config.depth).to(device)

        train_cfm(
            model,
            x_bootstrap,
            steps=config.ensemble_steps,
            batch_size=config.batch_size,
            lr=config.learning_rate,
            weight_decay=config.ensemble_weight_decay,
            smoothness_lambda=config.ensemble_smoothness_lambda,
            log_every=max(500, config.ensemble_steps // 6),
        )

        models.append(model.eval())

    return models
