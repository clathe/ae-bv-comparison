import numpy as np
import torch

from .base import GroundTruth


class Polynomial(GroundTruth):
    def __init__(self, degree: int, noise: float = 3.0, x_min: float = -1.0, x_max: float = 1.0, gt_sample_points: int = 15000, seed: int = 876):
        self.degree = degree
        self.noise = noise
        self.x_min = x_min
        self.x_max = x_max
        self.gt_sample_points = gt_sample_points
        self.coefficients = np.random.default_rng(seed).uniform(-7, 7, size=(degree + 1,))

    def get_ground_truth_distribution(self):
        x = np.linspace(self.x_min, self.x_max, self.gt_sample_points).reshape(-1, 1)
        y = np.polyval(self.coefficients, x)
        return x, y

    def get_noisy_samples(self, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
        x_samples = np.random.uniform(self.x_min, self.x_max, size=(num_samples, 1))
        y_samples = np.polyval(self.coefficients, x_samples) + np.random.normal(0, self.noise, size=(num_samples,1))
        return x_samples, y_samples

    def get_noise_free_targets(self, inputs: np.ndarray) -> np.ndarray:
        return np.polyval(self.coefficients, inputs)
