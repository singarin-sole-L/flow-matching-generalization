from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    dataset: str = "two_moons"
    n_train: int = 32
    n_test: int = 5000
    noise: float = 0.06
    scale: float = 2.0
    seed: int = 0

    hidden: int = 1024
    depth: int = 6
    batch_size: int = 512
    cfm_steps: int = 15000
    learning_rate: float = 2e-4

    weight_decay: float = 1e-2
    smoothness_lambda: float = 5e-2

    n_samples: int = 4096
    cfm_sampling_steps: int = 550
    efm_sampling_steps: int = 1400

    ensemble_size: int = 10
    bootstrap_fraction: float = 0.60
    ensemble_steps: int = 9000
    ensemble_weight_decay: float = 1e-3
    ensemble_smoothness_lambda: float = 3e-3

    nn_eps: float = 0.08
