# Flow Matching Regularization

Understanding overfitting and memorization in empirical Flow Matching models on small 2D datasets.

## Overview

This project studies how Flow Matching generative models can overfit when trained in very small-data regimes.  
It compares:

- Empirical Flow Matching (closed-form baseline)
- Conditional Flow Matching (neural velocity field)
- Regularized Conditional Flow Matching
- Bootstrap ensembles of neural flows

The goal is not to obtain state-of-the-art generative performance, but to diagnose memorization and test simple mitigation strategies.

![Methods comparison](figures/method_comparison.png)

## Main ideas

Flow Matching learns a time-dependent velocity field transporting a simple Gaussian distribution toward a target data distribution.

When the target distribution is represented by a very small finite training set, the learned field may collapse toward training samples instead of learning a smooth transport map. This project visualizes and quantifies this behaviour.

## Project structure

```bash
.
├── src/flow_matching/
│   ├── config.py
│   ├── data.py
│   ├── efm.py
│   ├── metrics.py
│   ├── models.py
│   ├── paths.py
│   ├── sampling.py
│   ├── training.py
│   ├── utils.py
│   └── visualization.py
│
├── scripts/
│   ├── run_experiment.py
│   └── export_figures.py
│
├── figures/
├── reports/
├── notebooks/
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

Fast test:

```bash
python scripts/run_experiment.py --fast
```

Full experiment:

```bash
python scripts/run_experiment.py --run_ensemble
```

Choose dataset:

```bash
python scripts/run_experiment.py --dataset gmm_blobs --run_ensemble
```

## Outputs

The experiment saves:

- generated samples
- training loss curves
- nearest-neighbor memorization metrics
- vector fields
- speed maps

inside:

```bash
outputs/
```

## Methods

### Empirical Flow Matching

Closed-form empirical vector field computed directly from the finite training set.  
It strongly highlights the memorization issue.

### Conditional Flow Matching

Neural approximation of the conditional velocity field using an MLP with sinusoidal time embeddings.

### Regularized CFM

Adds:

- weight decay
- spatial smoothness regularization

to reduce sharp attractors around training samples.

### Bootstrap ensemble

Averages several CFM models trained on bootstrapped subsets of the training data to reduce variance.

## Metrics

The project uses nearest-neighbor statistics between generated samples and:

- the training set
- a large independent test set

to quantify memorization.

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib
- Plotly
- Scikit-learn
- Pandas

## Author

Livio Singarin-Solé
