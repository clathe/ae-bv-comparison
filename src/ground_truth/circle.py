import numpy as np

from .base import GroundTruth


class Circle(GroundTruth):
    def __init__(
        self,
        radius: float = 1.0,
        noise: float = 0.5,
        label_noise: float = 0.1,  # maximum probability to flip each label
        label_noise_scale: float = 0.7,  # controls how quickly flip-probability falls off with distance from boundary
        x_min: float = -1.5,
        x_max: float = 1.5,
        gt_sample_points: int = 15000,
    ):
        self.radius = radius
        self.noise = noise
        self.label_noise = label_noise
        self.label_noise_scale = label_noise_scale
        self.x_min = x_min
        self.x_max = x_max
        self.gt_sample_points = gt_sample_points

    def _add_label_noise(self, y: np.ndarray, distances: np.ndarray) -> np.ndarray:
        """
        Flip labels with a probability that depends on distance to the decision boundary.
        distances: radial distances (shape (n,1)) used to compute distance to radius.
        """
        if self.label_noise <= 0.0:
            return y
        # distance to the boundary (absolute difference between radius and radius of point)
        dist_to_boundary = np.abs(distances - self.radius)  # shape (n,1)
        # per-sample flip probability: highest at the boundary and decays with distance
        p_vec = self.label_noise * np.exp(- (dist_to_boundary / max(self.label_noise_scale, 1e-12)) ** 2)
        p_vec = np.clip(p_vec, 0.0, 1.0)
        y_noisy = y.copy()
        mask = np.random.rand(y.shape[0], y.shape[1]) < p_vec
        y_noisy[mask] = 1 - y_noisy[mask]
        return y_noisy

    def get_ground_truth_distribution(self):
        n_side = max(1, int(np.ceil(np.sqrt(self.gt_sample_points))))
        coords = np.linspace(self.x_min, self.x_max, n_side)
        X1, X2 = np.meshgrid(coords, coords)
        x = np.column_stack([X1.ravel(), X2.ravel()])
        y = (np.sqrt(np.sum(x**2, axis=1, keepdims=True)) <= self.radius).astype(int)
        return x, y

    def get_noisy_samples(self, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
        x = np.random.uniform(self.x_min, self.x_max, size=(num_samples, 2))
        # compute true (noise-free) labels and distances first
        distances = np.sqrt(np.sum(x**2, axis=1, keepdims=True))
        y = (distances <= self.radius).astype(int)
        # add feature noise to inputs
        # x += np.random.normal(0, self.noise, size=x.shape)
        # flip labels with probability depending on distance to the radius
        y = self._add_label_noise(y, distances)
        return x, y

    def get_noise_free_targets(self, inputs: np.ndarray) -> np.ndarray:
        return (np.sqrt(np.sum(inputs**2, axis=1, keepdims=True)) <= self.radius).astype(int)
