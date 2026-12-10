"""Quadratic penalties that extend the least-squares objective.

A penalty adds residual rows R p / (delta s) to the weighted data residuals, so
the minimized objective is

    chi2 + || R p ||^2 / (delta s)^2,

with p a block of linear parameters and s their typical size, set by the fitter
from the data and the penalized columns. It is the Gaussian prior
R p ~ N(0, (delta s)^2)
and keeps the problem a least-squares one: separable fitters append the rows to
their linear system and solve it with the same bounded solvers.
"""

import numpy as np

__all__ = ['smoothness']


class _Smoothness:
    """Finite-difference rows on the weight grid of one template component."""

    def __init__(self, component, order, delta):
        self.component = component
        self.order = order
        self.delta = delta

    def resolve(self, model):
        """Global parameter names and penalty rows, shape (n_rows, n_names)."""
        leaf = model[self.component]
        shape = np.shape(getattr(leaf, 'weights', None))
        if not shape:
            raise ValueError(f'Component {self.component!r} has no weight grid to smooth.')
        owners = getattr(model, '_owners', {leaf.param_names[0]: (leaf, leaf.param_names[0])})
        global_names = {(id(owner), local): key for key, (owner, local) in owners.items()}
        names = [global_names[id(leaf), local] for local in leaf.param_names]
        return names, _difference_rows(shape, self.order)


def _difference_rows(shape, order):
    """Unit-step difference operator on a C-ordered grid of weights.

    order=1 gives one row w[j] - w[j+1] per neighbouring pair along every axis.
    order=2 gives one row per grid point with the discrete Laplacian, the sum
    over axes of w[j-1] - 2 w[j] + w[j+1] where both neighbours exist. These are
    the rows of Cappellari (2017, eq. 26) used by pPXF for reg_ord=1 and 2 with
    unit reg_step.
    """
    index = np.arange(int(np.prod(shape))).reshape(shape)
    rows = []
    if order == 1:
        for axis in range(len(shape)):
            lower = np.take(index, np.arange(shape[axis] - 1), axis=axis).ravel()
            upper = np.take(index, np.arange(1, shape[axis]), axis=axis).ravel()
            block = np.zeros((lower.size, index.size))
            block[np.arange(lower.size), lower] = 1.
            block[np.arange(lower.size), upper] = -1.
            rows.append(block)
        return np.vstack(rows)
    if order == 2:
        laplacian = np.zeros((index.size, index.size))
        for axis in range(len(shape)):
            for j in range(1, shape[axis] - 1):
                centre = np.take(index, j, axis=axis).ravel()
                laplacian[centre, np.take(index, j - 1, axis=axis).ravel()] += 1.
                laplacian[centre, centre] -= 2.
                laplacian[centre, np.take(index, j + 1, axis=axis).ravel()] += 1.
        return laplacian[np.any(laplacian != 0, axis=1)]
    raise ValueError('Smoothness order must be 1 or 2.')


def smoothness(component, delta, order=2):
    """Penalize rough template weights on their grid.

    Adds ||R w||^2 / (delta s)^2 to chi2, with R the finite differences of
    the weights w along each axis of their grid, for example age and
    metallicity of a stellar population library, and s the typical weight.
    It is the linear regularization of pPXF (``regul = 1/delta``,
    ``reg_ord=order``, unit ``reg_step``): weights that vary smoothly within
    delta are preferred, which turns sparse non-negative solutions into
    continuous star formation histories.

    Parameters
    ----------
    component : str or Model
        Template component, or its name, whose ``weights`` form the grid.
        Templates keep the shape of their leading axes.
    delta : float or 'auto'
        Allowed size of the differences relative to the typical weight
        s = median|data| / median|template|, fixed at the start of the fit:
        pPXF's scale after normalizing data and templates to unit median.
        Smaller values give smoother weights; pPXF's common regul = 100 is
        delta = 0.01. 'auto' calibrates delta for each spectrum: the smoothest
        weights whose chi2 exceeds the unpenalized chi2_0 by at most
        sqrt(2 N) chi2_0/N, with N fitted samples (Press et al. 1992; pPXF's
        recipe with errors rescaled to chi2_0/N = 1). It costs about ten fits.
    order : {1, 2}, optional
        1 penalizes first differences (the gradient); 2 (default) the discrete
        Laplacian, as pPXF does by default.

    Returns
    -------
    penalty
        Pass it, or a list of penalties, to a fitter as ``penalty=``.

    Notes
    -----
    Regularization changes the solution, not only its smoothness. Use it to
    derive masses, ages and star formation histories; kinematics alone do not
    need it. The grid steps are taken as unity, so the penalty depends on how
    the library samples each axis (for example uniformly in log age, but not
    in metallicity). Because chi2 grows with the signal-to-noise ratio, a
    fixed delta smooths faint spectra much more than bright ones; prefer
    'auto' for spectra of different quality. The reported ``stat`` stays
    chi2; ``fit_info`` holds ``penalty``, the added term, ``penalty_scales``,
    the typical weights s, and ``deltas``, the values used.
    """
    if order not in (1, 2):
        raise ValueError('Smoothness order must be 1 or 2.')
    if isinstance(delta, str):
        if delta != 'auto':
            raise ValueError("delta must be a positive number or 'auto'.")
    elif not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a positive number or 'auto'.")
    else:
        delta = float(delta)
    name = component if isinstance(component, str) else component.name
    return _Smoothness(name, order, delta)
