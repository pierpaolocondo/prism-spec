"""Test operator with a parameter: gain*R, linear in the source values."""
import numpy as np
from scipy.sparse import csr_matrix

from prism.modeling.operators.native import _Operator


class Gain(_Operator):
    """Fixed matrix scaled by a fitted gain; prediction = gain * (R @ source)."""

    def __init__(self, matrix, x, gain=1., bounds=(None, None), name='gain'):
        self.matrix = csr_matrix(matrix)
        self.x = np.asarray(x, dtype=float)
        self._init_parameters({'gain': gain}, name)
        self.gain.bounds = bounds

    def _prepare_grid(self, x):
        if np.shape(x) != (self.matrix.shape[0],):
            raise ValueError('Gain expects its own output grid.')
        return self._prepared_copy()

    def apply(self, values, gain):
        return gain*np.asarray(self.matrix @ np.asarray(values))

    def derivative(self, values, gain):
        return np.asarray(self.matrix @ np.asarray(values))[None]

    def __call__(self, values):
        return self.apply(values, self.gain.value)
