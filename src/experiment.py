from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, ClassVar

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator
from sklearn.metrics import log_loss, mean_squared_error

from centroids.mse_centroid import BregmanCentroidSquaredLoss
from ground_truth.base import GroundTruth


class LossName(StrEnum):
    SQUARED = "squared"
    CROSS_ENTROPY = "cross_entropy"

class LossFactory:
    @staticmethod
    def create_loss(loss_name: str) -> tuple[Callable[[np.ndarray, np.ndarray], float], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        if loss_name == "squared":
            return mean_squared_error, torch.nn.functional.mse_loss
        elif loss_name == "cross_entropy":
            return log_loss, torch.nn.functional.cross_entropy
        raise ValueError(f"Unknown loss function: {loss_name}")

@dataclass
class BestModelAndRisk:
    model: Any
    risk: float

def plot_graph(X_test: np.ndarray, function: GroundTruth, best_in_class_model_and_risk: BestModelAndRisk, centroid: BregmanCentroidSquaredLoss, model_params: dict):
    fig, ax = plt.subplots()
    ax.plot(X_test, function.get_noise_free_targets(X_test), label="Ground Truth")
    ax.plot(X_test, best_in_class_model_and_risk.model.predict(X_test), label="Best-in-Class")
    ax.plot(X_test, centroid.predict(X_test), label="Bregman Centroid")
    ax.scatter(*function.get_noisy_samples(num_samples=100), label="Samples")
    ax.legend()
    fig.tight_layout()
    ax.set_title(f"Model params: {model_params}")
    plt.show()

def plot_circle(X_test: np.ndarray, function: GroundTruth, best_in_class_model_and_risk: BestModelAndRisk, centroid: BregmanCentroidSquaredLoss, model_params: dict):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].scatter(X_test[:,0], X_test[:,1], c=best_in_class_model_and_risk.model.predict(X_test)[:, 1], marker='x', cmap='coolwarm')
    ax[0].set_title("Best-in-Class")
    ax[1].scatter(X_test[:,0], X_test[:,1], c=centroid.predict(X_test)[:, 1], marker='.', cmap='coolwarm')
    ax[1].set_title("Bregman Centroid")

    fig.suptitle(f"Hidden Layers: {model_params["hidden_sizes"]}")
    fig.tight_layout()
    plt.show()

def run_trial(function: GroundTruth, sample_size: int, Model_class: ClassVar[BaseEstimator | nn.Module], model_params: dict, loss_function: LossName, X_test: np.ndarray, y_test: np.ndarray, best_in_class_model_and_risk: BestModelAndRisk, centroid: BregmanCentroidSquaredLoss):
    X_train, y_train = function.get_noisy_samples(num_samples=sample_size)
    sklearn_loss, torch_loss = LossFactory.create_loss(loss_function)

    if issubclass(Model_class, nn.Module):
        f_erm = Model_class(**model_params, loss=torch_loss)
    else:
        f_erm = Model_class(**model_params)
    f_erm.fit(X_train, y_train)

    risk_f_erm = sklearn_loss(y_test, f_erm.predict(X_test))
    if risk_f_erm < best_in_class_model_and_risk.risk:
        best_in_class_model_and_risk.model = deepcopy(f_erm)
        best_in_class_model_and_risk.risk = risk_f_erm

    centroid.add_model(f_erm)

    # assume f_hat = f_erm
    risk_f_hat = risk_f_erm

    return risk_f_erm, risk_f_hat, best_in_class_model_and_risk

def run_experiment(function: GroundTruth, params: dict, n_trials: int, sample_size: int, Model_class, loss_function: LossName, plot_function: Callable[[np.ndarray, GroundTruth, BestModelAndRisk, BregmanCentroidSquaredLoss, dict], None], centroid_class):
    X_test, y_test = function.get_ground_truth_distribution()
    best_in_class_model_and_risk = BestModelAndRisk(model=None, risk=np.inf)
    sklearn_loss, _ = LossFactory.create_loss(loss_function)

    n_params = len(list(params.values())[0])
    for param_list in params.values():
        assert len(param_list) == n_params

    risk_bayes = np.full((n_params,), sklearn_loss(y_test, function.get_noise_free_targets(X_test)))
    risk_f_hat = np.empty((n_params, n_trials))
    risk_f_erm = np.empty((n_params, n_trials))
    risk_f_star = np.empty((n_params,))
    risk_bregman_centroid = np.empty((n_params,))

    approximation_error = np.empty((n_params,))
    estimation_bias = np.empty((n_params,))
    optimisation_error = np.empty((n_params,))
    estimation_variance = np.empty((n_params,))


    for param_idx in range(n_params):
        model_params = {
            k: v[param_idx] for k, v in params.items()
        }
        # comment if minimum should be taken over multiple models classes (param defines model class)
        best_in_class_model_and_risk = BestModelAndRisk(model=None, risk=np.inf)
        centroid = centroid_class()

        print(f"Run trials with model params {model_params}")
        for trial in range(n_trials):
            if trial % 100 == 0:
                print(f"Trial {trial + 1}/{n_trials}")

            risk_f_erm_for_trial, risk_f_hat_for_trial, best_in_class_model_and_risk = run_trial(
                function=function,
                sample_size=sample_size,
                Model_class=Model_class,
                model_params=model_params,
                loss_function=loss_function,
                X_test=X_test,
                y_test=y_test,
                best_in_class_model_and_risk=best_in_class_model_and_risk,
                centroid=centroid,
            )
            risk_f_hat[param_idx, trial] = risk_f_hat_for_trial
            risk_f_erm[param_idx, trial] = risk_f_erm_for_trial
        risk_f_star[param_idx] = best_in_class_model_and_risk.risk
        risk_bregman_centroid[param_idx] = sklearn_loss(y_test, centroid.predict(X_test))

        approximation_error[param_idx] = risk_f_star[param_idx] - risk_bayes[param_idx]
        estimation_bias[param_idx] = risk_bregman_centroid[param_idx] - risk_f_star[param_idx]
        optimisation_error[param_idx] = np.mean(risk_f_hat[param_idx] - risk_f_erm[param_idx])
        estimation_variance[param_idx] = np.mean(risk_f_erm[param_idx] - risk_bregman_centroid[param_idx])

        plot_function(X_test, function, best_in_class_model_and_risk, centroid, model_params)

    expected_risk_f_hat = np.mean(risk_f_hat, axis=1)
    return approximation_error, estimation_bias, optimisation_error, estimation_variance, risk_bayes, expected_risk_f_hat
