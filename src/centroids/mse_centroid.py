import numpy as np
import torch.nn as nn
from sklearn.base import BaseEstimator


class BregmanCentroidSquaredLoss:
    def __init__(self) -> None:
        self._models = []

    def add_model(self, model: nn.Module | BaseEstimator) -> None:
        self._models.append(model)

    def predict(self, X: np.ndarray) -> np.ndarray:
        predictions = []
        for model in self._models:
            predictions.append(model.predict(X))
        return np.mean(predictions, axis=0)