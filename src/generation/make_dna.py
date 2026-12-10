"""Generate two phase-opposed helices and their unperturbed guides."""
from math import pi
import numpy as np


def make_dna(n_samples=300, center_box=(0.0, 0.0), width=0.5,
             min_u=0.0, max_u=3 * pi, noise=0.05, random_state=None):
    if n_samples < 1 or width < 0 or noise < 0 or center_box[0] > center_box[1]:
        raise ValueError('Invalid DNA generation parameters')
    rng = np.random.default_rng(random_state)
    u = np.linspace(min_u, max_u, n_samples)
    guide1 = np.column_stack((width * np.cos(u), width * np.sin(u), u / pi))
    guide2 = np.column_stack((-width * np.cos(u), -width * np.sin(u), u / pi))
    guides = (guide1, guide2)
    points = np.concatenate(guides) + rng.uniform(*center_box, size=(2 * n_samples, 3))
    if noise:
        points += rng.normal(0, noise, size=points.shape)
    return [points.T.tolist(), guide1.T.tolist(), guide2.T.tolist()], [[0] * n_samples, [1] * n_samples]
