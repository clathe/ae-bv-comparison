from abc import ABC, abstractmethod

import numpy as np


class GroundTruth(ABC):

    @abstractmethod
    def get_ground_truth_distribution(self):
        raise NotImplementedError()

    @abstractmethod
    def get_noisy_samples(self, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError()

    @abstractmethod
    def get_noise_free_targets(self, inputs: np.ndarray) -> np.ndarray:
        raise NotImplementedError()