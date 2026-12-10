"""Generate uniformly sampled concentric spherical shells."""
import numpy as np


def make_spheres(n_samples=100, shuffle=None, noise=None, random_state=None, factor=0.5):
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 2:
        raise ValueError('n_samples must be an integer of at least two')
    if not 0 <= factor < 1 or (noise is not None and noise < 0):
        raise ValueError('Invalid sphere generation parameters')
    rng = np.random.default_rng(random_state)
    outer = (n_samples + 1) // 2
    labels = np.concatenate((np.zeros(outer, dtype=int), np.ones(n_samples - outer, dtype=int)))
    directions = rng.normal(size=(n_samples, 3))
    norms = np.linalg.norm(directions, axis=1)
    while np.any(norms == 0):
        mask = norms == 0
        directions[mask] = rng.normal(size=(mask.sum(), 3))
        norms = np.linalg.norm(directions, axis=1)
    points = directions / norms[:, None] * np.where(labels == 0, 1.0, factor)[:, None]
    if noise:
        points += rng.normal(0, noise, size=points.shape)
    if shuffle:
        order = rng.permutation(n_samples)
        points, labels = points[order], labels[order]
    return points.T.tolist(), labels.tolist()
