# Risk Decomposition Experiments

Repository for a presentation in the CDT Fundamentals of AI course, exploring concepts from the paper "Bias/Variance is not the same as Approximation/Estimation" (OpenReview: https://openreview.net/forum?id=4TnFbv16hK) through empirical bias/variance and approximation/estimation/optimization error decomposition.

## Environment Setup

Create and activate the Conda environment:

```sh
conda env create -f environment.yaml
conda activate risk-decomposition
```

File: [environment.yaml](environment.yaml)

## Core Structure

- Ground truth functions:

  - [`ground_truth.base.GroundTruth`](src/ground_truth/base.py) (abstract interface)
  - [`ground_truth.polynomial.Polynomial`](src/ground_truth/polynomial.py) (regression setting)
  - [`ground_truth.circle.Circle`](src/ground_truth/circle.py) (binary classification with controllable label noise)

- Models:

  - [`models.nn.SimpleNN`](src/models/nn.py) (feed-forward network with configurable hidden sizes, MSE or Cross-Entropy)

- Centroids (model aggregation for expected estimator behavior):

  - Regression: [`centroids.mse_centroid.BregmanCentroidSquaredLoss`](src/centroids/mse_centroid.py)
  - Classification: [`centroids.ce_centroid.BregmanCentroidCrossEntropy`](src/centroids/ce_centroid.py)

- Experiment orchestration:

  - [`experiment.run_experiment`](src/experiment.py)
  - [`experiment.run_trial`](src/experiment.py)
  - Plot helpers: [`experiment.plot_graph`](src/experiment.py), [`experiment.plot_circle`](src/experiment.py)
  - Loss configuration: [`experiment.LossName`](src/experiment.py), [`experiment.LossFactory.create_loss`](src/experiment.py)

- Interactive analysis: [src/experiment.ipynb](src/experiment.ipynb)

## Risk Decomposition

Inside [`experiment.run_experiment`](src/experiment.py), the following quantities are computed per hyperparameter configuration:

- Bayes risk: $R(f^\star_{\text{Bayes}})$ using noise-free targets from the ground truth.
- Best-in-class risk: $R(f^\star)$ minimal empirical model risk over trials.
- Approximation error: $R(f^\star) - R(f^\star_{\text{Bayes}})$.
- Estimation bias: $R(f_{\text{centroid}}) - R(f^\star)$ using centroid aggregation.
- Optimisation error: $\mathbb{E}[R(\hat f) - R(f_{\text{ERM}})]$.
- Estimation variance: $\mathbb{E}[R(f_{\text{ERM}}) - R(f_{\text{centroid}})]$.

Combined:

$$
\mathbb{E}[R(\hat f)] = R(f^\star_{\text{Bayes}}) + (R(f^\star) -
R(f^\star_{\text{Bayes}})) + (R(f_{\text{centroid}}) -
R(f^\star)) + \mathbb{E}[R(\hat f) -
R(f_{\text{ERM}})] +
\mathbb{E}[R(f_{\text{ERM}}) -
R(f_{\text{centroid}})].
$$

## Running Experiments

Example workflow (edit inside notebook or script):

1. Choose ground truth:

   - Polynomial regression: [`ground_truth.polynomial.Polynomial`](src/ground_truth/polynomial.py)
   - Circle classification: [`ground_truth.circle.Circle`](src/ground_truth/circle.py)

2. Define hyperparameter grid (e.g. hidden layer configurations) in the notebook.

3. Call [`run_experiment`](src/experiment.py) with:

   - Model class: [`models.nn.SimpleNN`](src/models/nn.py)
   - Loss: [`LossName.SQUARED`](src/experiment.py) or [`LossName.CROSS_ENTROPY`](src/experiment.py)
   - Centroid class: [`BregmanCentroidSquaredLoss`](src/centroids/mse_centroid.py) or [`BregmanCentroidCrossEntropy`](src/centroids/ce_centroid.py)

4. Visualize risk components using notebook plotting utilities.

## Notes

- MPS, CUDA, or CPU selection handled via device helper in the notebook.
- Centroid aggregation approximates expectation over random initialisations/training sets.
- Classification centroid uses geometric mean of probabilities (log-space averaging).

## Extending

Add new ground truth by subclassing [`GroundTruth`](src/ground_truth/base.py). Add new loss via [`LossFactory.create_loss`](src/experiment.py). Extend model class with extra regularization or architectures.
