"""Native fixed templates and B-splines with explicit numeric units."""
import copy
import numbers
import numpy as np
from scipy.interpolate import interp1d, BSpline as _ScipyBSpline
from ..component import Component, _Function
from ..composition import Model

__all__ = ['FixedTemplate', 'BSpline']


def _numeric_array(values, name):
    if hasattr(values, 'unit'):
        raise TypeError(f'Convert {name} to numeric values in explicit units before constructing a native model.')
    return np.asarray(values, dtype=float)


class _Template(_Function):
    def __init__(self, x, y, interp_kind, fill_value, bounds_error, name):
        self._init_parameters({}, name)
        self._x = _numeric_array(x, 'x').copy()
        self._y = _numeric_array(y, 'y').copy()
        if (self._x.ndim != 1 or self._x.size < 2 or self._y.shape != self._x.shape
                or not np.isfinite(self._x).all() or not np.isfinite(self._y).all()
                or not np.all(np.diff(self._x) > 0)):
            raise ValueError('Template x/y must be finite matching arrays with at least two increasing coordinates.')
        self._x.setflags(write=False)
        self._y.setflags(write=False)
        self._interp_kind = interp_kind
        self._fill_value = fill_value
        self._bounds_error = bool(bounds_error)
        self._interp = interp1d(self._x, self._y, kind=interp_kind, fill_value=fill_value,
                                bounds_error=bounds_error, assume_sorted=True)
        self._derivative = self._jacobian
        self.fit_deriv = self._jacobian

    def evaluate(self, x):
        return self._interp(_numeric_array(x, 'x'))

    def _jacobian(self, x):
        return np.empty((0, len(x)))


class FixedTemplate(Component):
    """Interpolate a fixed spectrum, with no fitted parameters.

    Parameters
    ----------
    x, y : array_like
        Finite numeric coordinates and values in explicit units. x must increase.
        Masked fitting windows must not be inserted as NaN in this template.
    interp_kind : str, optional
        SciPy interpolation kind, default 'linear'. Prepared once on construction.
    fill_value : float or str, optional
        Value outside the tabulated domain (default zero), or 'extrapolate'.
    bounds_error : bool, optional
        Raise outside the template domain, default False.
    name : str, optional
        Component label, default 'template'.

    Notes
    -----
    Compose with free continuum components directly, for example spline*template.
    The template arrays and interpolation setup are stored once, not per spaxel.
    Native fitting uses plain arrays in consistent numeric units.
    """
    def __init__(self, x, y, interp_kind='linear', fill_value=0., bounds_error=False,
                 name='template'):
        leaf = _Template(x, y, interp_kind, fill_value, bounds_error, name)
        leaf._model_class = type(self)
        Model.__init__(self, component=leaf)


class _Spline(_Function):
    def __init__(self, knots, degree, coefficients, name):
        self._knots = _numeric_array(knots, 'knots').copy()
        if isinstance(degree, bool) or not isinstance(degree, numbers.Integral) or degree < 0:
            raise ValueError('degree must be a nonnegative integer.')
        self._degree = int(degree)
        self._ncoeffs = self._knots.size-self._degree-1
        if (self._knots.ndim != 1 or not np.isfinite(self._knots).all()
                or self._ncoeffs < self._degree+1 or np.any(np.diff(self._knots) < 0)):
            raise ValueError('Provide a finite nondecreasing full knot vector with enough coefficients.')
        self._knots.setflags(write=False)
        parameters = {f'c{i}': 1. for i in range(self._ncoeffs)}
        unknown = set(coefficients)-set(parameters)
        if unknown:
            raise TypeError(f'Unknown spline coefficients: {sorted(unknown)}.')
        parameters.update(coefficients)
        self._init_parameters(parameters, name)
        self._separable_linear_params = self.param_names
        self._derivative = self._jacobian
        self.fit_deriv = self._jacobian
        self._grid = None
        self._basis = None

    def _prepare_grid(self, x):
        # Prepared state belongs to this evaluator, not to a global/grid cache.
        prepared = copy.copy(self)
        prepared._grid = x
        prepared._basis = _ScipyBSpline.design_matrix(
            _numeric_array(x, 'x'), self._knots, self._degree, extrapolate=True)
        prepared._derivative = prepared._jacobian
        prepared.fit_deriv = prepared._jacobian
        return prepared

    def _design(self, x):
        if self._basis is not None and x is self._grid:
            return self._basis
        return _ScipyBSpline.design_matrix(
            _numeric_array(x, 'x'), self._knots, self._degree, extrapolate=True)

    def evaluate(self, x, *coefficients):
        basis = self._design(x)
        return basis @ np.asarray(coefficients)

    def _jacobian(self, x, *coefficients):
        return self._design(x).toarray().T


class BSpline(Component):
    """Fit native scalar coefficients multiplying fixed B-spline basis functions.

    Parameters
    ----------
    knots : array_like
        Full nondecreasing knot vector, including repeated boundary knots, in
        the numeric coordinate units. There are len(knots)-degree-1 coefficients.
    degree : int, optional
        Polynomial degree, default 3 (cubic).
    name : str, optional
        Component label, default 'BSpline'.
    **coefficients
        Numeric initial values c0, c1, ...; omitted coefficients default to one.

    Notes
    -----
    The profile is basis @ coefficients. Fitting and batch evaluators prepare
    its sparse basis once per grid; derivatives are the basis functions. SciPy
    defines the basis and polynomial extrapolation outside its base interval.
    Bounds, fixed states and links are set through the native parameters.
    """
    def __init__(self, knots, degree=3, name='BSpline', **coefficients):
        leaf = _Spline(knots, degree, coefficients, name)
        leaf._model_class = type(self)
        Model.__init__(self, component=leaf)
