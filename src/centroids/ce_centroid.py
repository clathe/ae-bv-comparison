import numpy as np
import torch.nn as nn
from sklearn.base import BaseEstimator


class BregmanCentroidCrossEntropy:
    def __init__(self) -> None:
        self._models = []

    def add_model(self, model: nn.Module | BaseEstimator) -> None:
        self._models.append(model)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = [model.predict(X) for model in self._models]
        preds = np.asarray(preds)  # shape (n_models, n_samples, ...) or (n_models, n_samples)
        eps = 1e-12
        preds = np.clip(preds, eps, None)
        log_preds = np.log(preds)
        avg_log = np.mean(log_preds, axis=0)
        geom_mean = np.exp(avg_log)
        # normalize: if 2D (n_samples, n_classes) normalize per sample across classes
        if geom_mean.ndim == 2:
            sums = geom_mean.sum(axis=1, keepdims=True)
            sums[sums == 0] = 1.0
            return geom_mean / sums
        else:
            s = geom_mean.sum()
            return geom_mean / s if s != 0 else geom_mean