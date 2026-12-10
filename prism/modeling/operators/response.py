"""Instrumental response: a fixed sparse matrix from model samples to data samples.

The observed spectrum is ``h = R @ f(x, θ)``. Rows of ``R`` index the data
grid ``xout``, columns the model grid ``x``. The matrix acts on sampled
densities: no normalization is implied, and flux leaving the band is lost.
Since ``R`` is fixed, the chain rule for the source is ``J_h = R @ J_f``.

Grids are numeric, in the unit of the model coordinate. A calibration read from
a file is taken to be in the observed frame; ``redshift`` maps it to a
rest-frame model with ``x_rest = x_obs/(1+z)``. The matrix needs no change,
because rescaling a grid leaves the ratios of its bin widths unchanged.
"""

import numpy as np
from astropy.io import fits
from scipy.sparse import csr_matrix
from scipy.special import ndtr

from .native import _Operator

__all__ = ['Response']

SIGMA2FWHM = 2*np.sqrt(2*np.log(2))


def _grid(values, name):
    """Own a finite, strictly increasing numeric 1-D grid."""
    if hasattr(values, 'unit'):
        raise TypeError(f'Response {name} grid must be numeric, in the unit of the model coordinate.')
    grid = np.array(values, dtype=float, copy=True)
    if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError(f'Response {name} grid must be a non-empty, finite and strictly increasing 1-D array.')
    return grid


def _edges(centers):
    """Contiguous bin edges from centers, extending half a step at each end."""
    if len(centers) < 2:
        raise ValueError('Integrating over bins requires at least two grid centers.')
    return np.r_[centers[0] - (centers[1] - centers[0])/2,
                 (centers[:-1] + centers[1:])/2,
                 centers[-1] + (centers[-1] - centers[-2])/2]


def _same(a, b):
    return a.shape == b.shape and np.allclose(a, b, rtol=0., atol=np.finfo(float).eps*max(1., np.abs(b).max()))


def _interpolation(grid, requested):
    """Sparse linear interpolation from grid to requested points; zero outside."""
    index = np.searchsorted(grid, requested)
    inside = (requested >= grid[0]) & (requested <= grid[-1])
    left = np.clip(index - 1, 0, len(grid) - 1)
    right = np.clip(index, 0, len(grid) - 1)
    span = grid[right] - grid[left]
    fraction = np.divide(requested - grid[left], span, out=np.zeros_like(requested), where=span > 0)
    rows = np.flatnonzero(inside)
    return csr_matrix((np.r_[1 - fraction[rows], fraction[rows]],
                       (np.r_[rows, rows], np.r_[left[rows], right[rows]])),
                      shape=(len(requested), len(grid)))


def _gaussian_matrix(x, xout, sigma):
    """Integrate a Gaussian centred on each model sample over the data bins.

    A model density f(x_j) carries flux f(x_j) Δx_j. The fraction P_ij of a
    Gaussian of width sigma_j that falls in data bin i is redistributed there,
    and dividing by Δxout_i returns a density: R_ij = P_ij Δx_j / Δxout_i.
    """
    edges, edges_out = _edges(x), _edges(xout)
    width, width_out = np.diff(edges), np.diff(edges_out)
    data, rows, columns = [], [], []
    for j, (center, scale) in enumerate(zip(x, sigma)):
        # Only bins within ±8 sigma: the omitted Gaussian mass is below 1.3e-15.
        start = max(0, np.searchsorted(edges_out, center - 8*scale, side='right') - 1)
        stop = min(len(xout), np.searchsorted(edges_out, center + 8*scale, side='left'))
        i = np.arange(start, stop)
        fraction = ndtr((edges_out[i+1] - center)/scale) - ndtr((edges_out[i] - center)/scale)
        density = fraction*width[j]/width_out[i]
        keep = density > 0
        data.extend(density[keep])
        rows.extend(i[keep])
        columns.extend([j]*np.count_nonzero(keep))
    return csr_matrix((data, (rows, columns)), shape=(len(xout), len(x)))


def _read(filename):
    """Matrix, grids and stored state of a Prism operator or calibration file."""
    from .storage import _read_operator
    with fits.open(filename) as hdus:
        prism = hdus[0].header.get('FORMAT') == 'PRISMLIN'
        if not prism:
            # Calibration archive layout: wavelength (ext 1), dense matrix (ext 2).
            x = np.asarray(hdus[1].data, dtype=float)
            matrix = csr_matrix(np.asarray(hdus[2].data, dtype=float))
            return matrix, x, x, {'kind': 'calibration'}
    return _read_operator(filename)


def _crop(matrix, x, xout, requested):
    """Keep the data rows needed to predict requested points and their sources.

    A square same-grid calibration keeps one contiguous range for rows and
    columns, so input and output grids stay equal; the requested points must
    lie on that grid within half a step, one per calibration bin.
    """
    first = max(0, np.searchsorted(xout, requested[0], side='right') - 1)
    last = min(len(xout) - 1, np.searchsorted(xout, requested[-1], side='left'))
    support = matrix[first:last+1].indices
    if matrix.shape[0] == matrix.shape[1] and _same(x, xout):
        index = np.searchsorted(xout, requested).clip(1, len(xout) - 1)
        nearest = np.where(np.abs(requested - xout[index-1]) <= np.abs(xout[index] - requested), index-1, index)
        tolerance = 0.5*np.diff(xout).min() + np.finfo(float).eps*max(1., np.abs(xout).max())
        if np.any(np.abs(xout[nearest] - requested) > tolerance):
            raise ValueError('Requested points must lie on the calibration grid within half a step.')
        if np.any(np.diff(nearest) <= 0):
            raise ValueError('Requested points must map to distinct, increasing calibration bins.')
        start = min(first, support.min()) if support.size else first
        stop = max(last, support.max()) + 1 if support.size else last + 1
        return matrix[start:stop, start:stop], x[start:stop], xout[start:stop]
    start, stop = (support.min(), support.max() + 1) if support.size else (0, matrix.shape[1])
    return matrix[first:last+1, start:stop], x[start:stop], xout[first:last+1]


class Response(_Operator):
    """Fixed linear response from a model grid ``x`` to a data grid ``xout``.

    Use it in a pipe, ``source | response``, or pass it to ``Dataset(response=...)``.
    The source is evaluated on ``x``; the matrix gives the prediction on
    ``xout``. When the model is evaluated elsewhere, for example on a plotting
    grid, the prediction on ``xout`` is linearly interpolated, and is zero
    outside it. This is point sampling, not integration over new bins.

    Args:
        matrix: Real coefficients with shape ``(len(xout), len(x))``, dense or
            sparse. They act on sampled densities; no normalization is applied.
        x: Increasing model grid, numeric, in the unit of the model coordinate.
        xout: Increasing data grid. Defaults to ``x`` for a square matrix.
        name: Component name in model expressions.

    Examples:
        >>> rsp = Response.gaussian(wave, fwhm=2.6)              # FWHM in units of wave
        >>> rsp = Response.from_instrument('MUSE-WFM', wave, redshift=0.05)
        >>> model = source | rsp
    """

    def __init__(self, matrix, x, xout=None, name='rsp'):
        matrix = csr_matrix(matrix, dtype=float)
        matrix.check_format(full_check=True)
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError('Response coefficients must be finite real numbers.')
        self.x = _grid(x, 'model')
        self.xout = self.x if xout is None else _grid(xout, 'data')
        if matrix.shape != (len(self.xout), len(self.x)):
            raise ValueError(f'Response matrix shape {matrix.shape} must be (len(xout), len(x)) = '
                             f'{(len(self.xout), len(self.x))}.')
        self.matrix = matrix
        self.recipe = {}
        self._requested = None
        self._action = matrix
        self._init_parameters({}, name)

    @classmethod
    def gaussian(cls, x, fwhm, xout=None, name='rsp'):
        """Gaussian line-spread function integrated over the data bins.

        Each model sample spreads into a Gaussian of the given FWHM, centred on
        it, and the fraction falling in each data bin is collected there. With
        ``xout`` coarser than ``x`` this evaluates the model on a fine grid and
        integrates it over the data pixels.

        Args:
            x: Increasing model grid.
            fwhm: FWHM in units of ``x``, evaluated at the model samples: a
                number, an array matching ``x``, or a function of ``x``. For a
                resolving power R, use ``fwhm=lambda w: w/R``.
            xout: Increasing data grid; defaults to ``x``.
            name: Component name.
        """
        x = _grid(x, 'model')
        xout = x if xout is None else _grid(xout, 'data')
        width = np.broadcast_to(np.asarray(fwhm(x) if callable(fwhm) else fwhm, dtype=float), x.shape)
        if not np.all(np.isfinite(width)) or np.any(width <= 0):
            raise ValueError('The FWHM must be finite and positive at every model sample.')
        return cls(_gaussian_matrix(x, xout, width/SIGMA2FWHM), x, xout, name=name)

    @classmethod
    def from_fits(cls, filename, x=None, redshift=0., name='rsp'):
        """Read a saved response or an instrument calibration.

        Accepts files written by :meth:`save` and the calibration layout of the
        instrument archive (wavelength in extension 1, dense matrix in 2).

        Args:
            filename: FITS file.
            x: Requested data points. When given, only the rows that predict
                them and the model samples that feed those rows are kept.
            redshift: Maps the stored, observed-frame grids to a rest-frame
                model: ``x = x_stored/(1+redshift)``. Leave 0 for a file saved
                from a response already in the model frame.
            name: Component name.
        """
        if not np.isfinite(redshift) or redshift <= -1:
            raise ValueError('Response redshift must be finite and greater than -1.')
        matrix, grid, grid_out, _ = _read(filename)
        if x is not None:
            # Match in the stored frame, then map the kept grids.
            requested = _grid(x, 'requested')*(1 + redshift)
            matrix, grid, grid_out = _crop(matrix, grid, grid_out, requested)
        return cls(matrix, grid/(1 + redshift), grid_out/(1 + redshift), name=name)

    @classmethod
    def from_instrument(cls, instrument, x, redshift=0., name='rsp'):
        """Read a registered instrument calibration around the data points ``x``.

        Args:
            instrument: Archive name, see ``list_instruments()``.
            x: Data points, in the frame of the model.
            redshift: Maps the observed-frame calibration to a rest-frame
                model, as in :meth:`from_fits`.
            name: Component name.
        """
        from .archive import _calibration_path
        response = cls.from_fits(_calibration_path(instrument), x=x, redshift=redshift, name=name)
        response.recipe = {'type': 'instrument', 'instrument': instrument, 'redshift': float(redshift)}
        response._requested = _grid(x, 'requested')
        return response

    def save(self, filename, overwrite=False):
        """Write the matrix and grids losslessly to a Prism operator FITS file."""
        from .storage import _write_operator
        _write_operator(self, filename, overwrite=overwrite)

    def _prepare_grid(self, x):
        # Fold on xout, then sample the requested points: one sparse matrix.
        prepared = self._prepared_copy()
        requested = np.asarray(x, dtype=float).ravel()
        if not _same(requested, self.xout):
            prepared._action = (_interpolation(self.xout, requested) @ self.matrix).tocsr()
        return prepared

    def apply(self, values):
        """Apply the response to values or Jacobian columns of shape (len(x),) or (len(x), k)."""
        unit = getattr(values, 'unit', None)
        array = np.asarray(values if unit is None else values.to_value(unit))
        if array.ndim not in (1, 2) or array.shape[0] != self._action.shape[1]:
            raise ValueError(f'Response expects {self._action.shape[1]} model samples along the first axis; '
                             f'got shape {array.shape}.')
        result = np.asarray(self._action @ array)
        return result if unit is None else result*unit

    def derivative(self, values):
        return np.empty((0, self._action.shape[0]))

    def __call__(self, values):
        """Apply the matrix to model values sampled on ``x``; returns values on ``xout``."""
        return self._prepare_grid(self.xout).apply(values)

    def __repr__(self):
        shape = 'x'.join(map(str, self.matrix.shape))
        source = f", instrument='{self.recipe['instrument']}'" if self.recipe else ''
        return f"<Response({shape}{source}, name='{self.name}')>"


def _is_response_pipe(model):
    """True for ``source | Response``: the source is the intrinsic model."""
    return getattr(model, 'op', None) == '|' and isinstance(getattr(model, 'right', None), Response)
