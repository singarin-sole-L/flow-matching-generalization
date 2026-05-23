import pandas as pd
import torch


@torch.no_grad()
def nearest_neighbor_summary(a: torch.Tensor, b: torch.Tensor, eps: float = 0.08):
    distances = torch.cdist(a, b)
    mins = distances.min(dim=1).values

    return {
        "mean": float(mins.mean().item()),
        "median": float(mins.median().item()),
        "frac_lt_eps": float((mins < eps).float().mean().item()),
    }


def build_metrics_table(samples: dict, x_train, x_test, eps: float = 0.08):
    rows = []

    for name, x_gen in samples.items():
        train_metrics = nearest_neighbor_summary(x_gen, x_train, eps=eps)
        test_metrics = nearest_neighbor_summary(x_gen, x_test, eps=eps)

        rows.append(
            {
                "method": name,
                "train_mean": train_metrics["mean"],
                "test_mean": test_metrics["mean"],
                "train_frac_lt_eps": train_metrics["frac_lt_eps"],
                "test_frac_lt_eps": test_metrics["frac_lt_eps"],
                "mean_gap_test_minus_train": test_metrics["mean"] - train_metrics["mean"],
                "frac_gap_test_minus_train": test_metrics["frac_lt_eps"] - train_metrics["frac_lt_eps"],
            }
        )

    return pd.DataFrame(rows)
