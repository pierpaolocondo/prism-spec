"""Native linear operators acting on a source spectrum without a stored matrix.

An operator is linear in the source values but may depend non-linearly on its
own scalar parameters. The evaluation engine uses one contract for every
operator in a pipe ``source | operator``:

- ``_prepare_grid(x)`` returns a prepared copy for the requested output
  coordinates ``x``; its ``x`` attribute is the input grid on which the source
  is evaluated.
- ``apply(values, *parameters)`` maps source values of shape ``(n_in,)`` or
  ``(n_in, k)`` to ``(n_out,)`` or ``(n_out, k)``. Source Jacobian columns pass
  through the same call, which gives the chain rule for source parameters.
- ``derivative(values, *parameters)`` returns ``(n_parameters, n_out)``, the
  derivative of the output with respect to the operator's own parameters.
"""

import copy

import numpy as np

from ..parameters import _ScalarOwner

__all__ = []


class _Operator(_ScalarOwner):
    """Base class for native operators with scalar parameters.

    Subclasses implement ``_prepare_grid`` and ``apply``. They may override
    ``derivative`` with an analytic form; the default differentiates ``apply``
    numerically with respect to the operator parameters only, so the rest of
    the model keeps its analytic Jacobian.
    """

    n_inputs = 1
    n_outputs = 1

    def _prepare_grid(self, x):
        raise NotImplementedError

    def apply(self, values, *parameters):
        raise NotImplementedError

    def derivative(self, values, *parameters):
        """Central differences of ``apply`` in each operator parameter."""
        parameters = np.asarray(parameters, dtype=float)
        rows = []
        for k, value in enumerate(parameters):
            step = 6e-6*max(abs(value), 1.0)   # ~ eps**(1/3), optimal for central differences
            upper, lower = parameters.copy(), parameters.copy()
            upper[k] += step
            lower[k] -= step
            rows.append((self.apply(values, *upper) - self.apply(values, *lower))/(2*step))
        return np.asarray(rows).reshape(len(parameters), -1)

    def _prepared_copy(self):
        # Prepared numerical state belongs to one evaluation. Parameters are
        # shared with the original so links and fitted values stay live.
        return copy.copy(self)
