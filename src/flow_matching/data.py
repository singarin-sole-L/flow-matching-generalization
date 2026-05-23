import numpy as np
import torch
from sklearn.datasets import make_moons, make_blobs


def sample_dataset(dataset: str, n: int, noise: float, scale: float = 2.0, random_state: int = 0) -> np.ndarray:
    if dataset == "two_moons":
        x, _ = make_moons(n_samples=n, noise=noise, random_state=random_state)
    elif dataset == "gmm_blobs":
        x, _ = make_blobs(n_samples=n, centers=8, cluster_std=0.35, random_state=random_state)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    x = x.astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    x = x / (x.std(axis=0, keepdims=True) + 1e-8)
    return x * scale


def make_train_test_tensors(config, device):
    x_train_np = sample_dataset(config.dataset, config.n_train, config.noise, config.scale, config.seed)
    x_test_np = sample_dataset(config.dataset, config.n_test, config.noise, config.scale, config.seed)
    x_train = torch.tensor(x_train_np, device=device)
    x_test = torch.tensor(x_test_np, device=device)
    return x_train, x_test, x_train_np, x_test_np
