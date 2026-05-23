import argparse
from pathlib import Path
import sys

import torch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from flow_matching.config import ExperimentConfig
from flow_matching.utils import seed_all, get_device
from flow_matching.data import make_train_test_tensors
from flow_matching.models import VelocityFieldMLP
from flow_matching.training import train_cfm, train_bootstrap_ensemble, ensemble_mean_velocity
from flow_matching.sampling import sample_from_model, euler_sampler
from flow_matching.efm import sample_from_efm, efm_velocity_closed_form
from flow_matching.metrics import build_metrics_table
from flow_matching.visualization import plot_samples, plot_loss, export_field_and_speed


def main():
    parser = argparse.ArgumentParser(description="Run Flow Matching overfitting experiment.")
    parser.add_argument("--dataset", default="two_moons", choices=["two_moons", "gmm_blobs"])
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--run_ensemble", action="store_true")
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()

    config = ExperimentConfig(dataset=args.dataset)

    if args.fast:
        config.cfm_steps = 1500
        config.ensemble_steps = 800
        config.ensemble_size = 3
        config.n_test = 1000
        config.hidden = 128
        config.depth = 3
        config.batch_size = 128
        config.n_samples = 512
        config.cfm_sampling_steps = 100
        config.efm_sampling_steps = 200

    seed_all(config.seed)
    device = get_device()

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    x_train, x_test, x_train_np, x_test_np = make_train_test_tensors(config, device)

    # EFM baseline
    x_gen_efm = sample_from_efm(
        x_train,
        n_samples=config.n_samples,
        n_steps=config.efm_sampling_steps if not args.fast else 400,
    )

    # CFM without regularization
    cfm_unreg = VelocityFieldMLP(hidden=config.hidden, depth=config.depth).to(device)
    loss_unreg = train_cfm(
        cfm_unreg,
        x_train,
        steps=config.cfm_steps,
        batch_size=config.batch_size,
        lr=config.learning_rate,
    )
    x_gen_unreg = sample_from_model(
        cfm_unreg,
        n_samples=config.n_samples,
        n_steps=config.cfm_sampling_steps if not args.fast else 200,
    )

    # CFM with regularization
    cfm_reg = VelocityFieldMLP(hidden=config.hidden, depth=config.depth).to(device)
    loss_reg = train_cfm(
        cfm_reg,
        x_train,
        steps=config.cfm_steps,
        batch_size=config.batch_size,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        smoothness_lambda=config.smoothness_lambda,
    )
    x_gen_reg = sample_from_model(
        cfm_reg,
        n_samples=config.n_samples,
        n_steps=config.cfm_sampling_steps if not args.fast else 200,
    )

    samples = {
        "EFM": x_gen_efm,
        "CFM unreg": x_gen_unreg,
        "CFM reg": x_gen_reg,
    }

    velocity_functions = {
        "efm": lambda x, t: efm_velocity_closed_form(x, t, x_train),
        "cfm_unreg": lambda x, t: cfm_unreg(x, t),
        "cfm_reg": lambda x, t: cfm_reg(x, t),
    }

    if args.run_ensemble:
        ensemble = train_bootstrap_ensemble(config, x_train, device)
        x_gen_ens = euler_sampler(
            lambda x, t: ensemble_mean_velocity(x, t, ensemble),
            n_samples=config.n_samples,
            n_steps=config.cfm_sampling_steps if not args.fast else 200,
            device=device,
        )
        samples["Ensemble mean"] = x_gen_ens
        velocity_functions["ensemble_mean"] = lambda x, t: ensemble_mean_velocity(x, t, ensemble)

    metrics = build_metrics_table(samples, x_train, x_test, eps=config.nn_eps)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    print(metrics)

    plot_samples(x_train_np, samples, save_path=str(figures_dir / "samples.png"))
    plot_loss(loss_unreg, "CFM unregularized loss", save_path=str(figures_dir / "loss_unreg.png"))
    plot_loss(loss_reg, "CFM regularized loss", save_path=str(figures_dir / "loss_reg.png"))

    for name, fn in velocity_functions.items():
        export_field_and_speed(
            fn,
            t0=0.92,
            data_points=x_train_np,
            output_prefix=str(figures_dir / f"{name}_t0p92"),
            device=device,
        )

    print(f"Saved outputs in {output_dir}")


if __name__ == "__main__":
    main()
