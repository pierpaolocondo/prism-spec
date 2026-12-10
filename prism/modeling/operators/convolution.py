"""Convolution operators evaluated with fast Fourier transforms.

Both operators convolve a source spectrum f with a kernel K in a coordinate t,
either the native coordinate (``t = x``) or its logarithm (``t = ln x``):

    g(t) = integral K(D) f(t - D) dD.

The source is evaluated on a uniform lattice in t that extends beyond the
requested coordinates by the largest kernel offset. The convolution is a
product of real FFTs with zero padding, so no periodic wrap-around reaches the
requested range. The result is interpolated onto the requested coordinates
with four-point Lagrange (cubic) weights, whose error scales as step**4.
Prism components are evaluated at sample coordinates, and so is this output:
no integration over pixel widths is implied.

``Convolution`` samples a user kernel in real space. Subclasses may instead give
an analytic Fourier transform, as ``prism.modeling.astro.LOSVD`` does for a
line-of-sight velocity distribution narrower than the lattice step.
"""

import numpy as np
from scipy import fft, sparse

from .native import _Operator

__all__ = ['Convolution']

# Kernel extent, in units of the largest dispersion, kept inside the lattice.
# The Gaussian mass beyond 6 sigma is ~2e-9.
_SIGMA_REACH = 6.0


def _lagrange(f):
    """Four-point Lagrange weights at fraction f in [0, 1) and their derivatives d/df.

    The stencil holds the lattice points at offsets -1, 0, 1, 2 from the point
    below; both arrays have shape (f.size, 4).
    """
    weights = np.column_stack([-f*(f - 1)*(f - 2)/6,
                               (f + 1)*(f - 1)*(f - 2)/2,
                               -(f + 1)*f*(f - 2)/2,
                               (f + 1)*f*(f - 1)/6])
    slopes = np.column_stack([-(3*f**2 - 6*f + 2)/6,
                              (3*f**2 - 4*f - 1)/2,
                              -(3*f**2 - 2*f - 2)/2,
                              (3*f**2 - 1)/6])
    return weights, slopes


def _cubic_interpolation(t, start, step, size):
    """Sparse four-point Lagrange interpolation from a uniform lattice onto t.

    Parameters
    ----------
    t : ndarray
        Target coordinates.
    start, step : float
        First lattice coordinate and lattice spacing.
    size : int
        Number of lattice points.

    Returns
    -------
    scipy.sparse.csr_matrix
        Matrix of shape (t.size, size); each row holds the weights of the
        lattice points at offsets -1, 0, 1, 2 from the point below t.
    """
    position = (t - start)/step
    below = np.floor(position).astype(int)
    columns = below[:, None] + np.arange(-1, 3)
    if columns.min() < 0 or columns.max() >= size:
        raise ValueError('Interpolation stencil exceeds the convolution lattice.')
    weights, _ = _lagrange(position - below)
    rows = np.repeat(np.arange(t.size), 4)
    return sparse.csr_matrix((weights.ravel(), (rows, columns.ravel())), shape=(t.size, size))


def _range(parameter):
    """Interval spanned by a parameter during a fit: its value if fixed, else its bounds."""
    value = parameter.value
    if parameter.fixed or parameter.tied:
        return value, value
    lower, upper = parameter.bounds
    if lower is None or upper is None:
        raise ValueError(f"Set finite bounds on '{parameter.name}': they define the convolution range.")
    return min(lower, value), max(upper, value)


class _FourierConvolution(_Operator):
    """Shared lattice, padding, FFT application and output interpolation.

    Subclasses define the kernel through ``_transform(omega, *parameters)``,
    the Fourier transform K(omega) = integral K(D) exp(-i omega D) dD, and
    optionally ``_transform_derivative``. They also declare the offset range
    the kernel can reach: ``_shift_range()`` for its centre and ``_support()``
    for its half-width around that centre, both in units of t.
    """

    def _setup(self, logarithmic, oversample):
        if isinstance(oversample, bool) or not isinstance(oversample, (int, np.integer)) or oversample < 1:
            raise ValueError('oversample must be a positive integer.')
        self.logarithmic = bool(logarithmic)
        self.oversample = int(oversample)

    def _shift_range(self):
        return 0.0, 0.0

    def _support(self):
        raise NotImplementedError

    def _transform_derivative(self, omega, *parameters):
        return None

    def _coordinate(self, x):
        x = np.asarray(x, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise ValueError('Convolution requires finite coordinates.')
        if self.logarithmic:
            if np.any(x <= 0):
                raise ValueError('A logarithmic convolution requires positive coordinates.')
            return np.log(x)
        return x

    def _prepare_grid(self, x):
        t = self._coordinate(x)
        spacings = np.diff(np.unique(t))
        if spacings.size == 0:
            raise ValueError('Convolution requires at least two distinct coordinates.')
        step = spacings.min()/self.oversample

        # The kernel centre moves within [shift_min, shift_max]. A whole-step
        # reference shift moves the output lattice, so the FFT kernel only
        # carries the residual offset and the padding stays small.
        shift_min, shift_max = self._shift_range()
        reach = self._support()
        reference = step*np.round(0.5*(shift_min + shift_max)/step)

        # Input lattice: every t - D with D in [shift_min - reach, shift_max + reach],
        # plus two steps for the interpolation stencil. It is anchored on the
        # first requested coordinate, so a grid uniform in t with the same step
        # (oversample=1), or a multiple of it, falls on lattice points and needs
        # neither source nor output interpolation.
        below = int(np.ceil((shift_max + reach)/step)) + 2
        above = int(np.ceil((reach - shift_min)/step)) + 2
        lower = t.min() - below*step
        size = below + int(np.ceil((t.max() - t.min())/step)) + above + 1
        padding = int(np.ceil((max(shift_max - reference, reference - shift_min) + reach)/step)) + 1
        length = fft.next_fast_len(size + padding, real=True)

        prepared = self._prepared_copy()
        lattice = lower + step*np.arange(size)
        prepared.x = np.exp(lattice) if self.logarithmic else lattice
        prepared._size = size
        prepared._length = length
        prepared._step = step
        prepared._reference = reference
        prepared._omega = 2*np.pi*fft.rfftfreq(length, d=step)
        # The output lattice is the input lattice displaced by the reference shift.
        position = (t - lower - reference)/step
        if np.allclose(position, np.round(position), rtol=0., atol=1e-9):
            # Requested coordinates are lattice points: resampling is a selection,
            # a slice view when they are consecutive.
            index = np.round(position).astype(int)
            if np.all(np.diff(index) == 1):
                index = slice(index[0], index[-1] + 1)
            prepared._selection, prepared._interpolation = index, None
        else:
            prepared._selection = None
            prepared._interpolation = _cubic_interpolation(t, lower + reference, step, size)
        prepared._cached_key = None
        return prepared

    def _transfer(self, parameters):
        # Kernel transform for the residual offset D - reference.
        return self._transform(self._omega, *parameters)*np.exp(1j*self._omega*self._reference)

    def _spectrum(self, values):
        """Real FFT of the padded source, one row per column of ``values``.

        Transforms run along contiguous rows, which is several times faster
        than along the first axis. Read-only inputs, such as fixed template
        columns, cannot change between calls: their transform is kept until a
        different array arrives.
        """
        if values.flags.writeable:
            return fft.rfft(values.T, n=self._length, axis=-1)
        key = (values.__array_interface__['data'][0], values.shape, values.strides)
        if getattr(self, '_cached_key', None) != key:
            self._cached_spectrum = fft.rfft(values.T, n=self._length, axis=-1)
            self._cached_key = key
        return self._cached_spectrum

    def _resample(self, lattice):
        """Lattice rows (..., size) -> requested coordinates (..., n_out)."""
        if self._selection is not None:
            return lattice[..., self._selection]
        return (self._interpolation @ lattice.T).T

    def _convolve(self, values, transfer):
        lattice = fft.irfft(self._spectrum(values)*transfer, n=self._length, axis=-1)[..., :self._size]
        return self._resample(lattice).T

    def apply(self, values, *parameters):
        """Convolve source values sampled on ``self.x``; columns are independent spectra."""
        values = np.asarray(values, dtype=float)
        if values.shape[0] != self._size or values.ndim not in (1, 2):
            raise ValueError(f'Convolution expects {self._size} samples along the first axis; got {values.shape}.')
        return self._convolve(values, self._transfer(parameters))

    def derivative(self, values, *parameters):
        """Output derivatives with respect to the kernel parameters, (n_parameters, n_out)."""
        derivative = self._transform_derivative(self._omega, *parameters)
        if derivative is None:
            return super().derivative(values, *parameters)
        derivative = np.asarray(derivative)*np.exp(1j*self._omega*self._reference)
        spectrum = fft.rfft(np.asarray(values, dtype=float), n=self._length)
        lattice = fft.irfft(spectrum*derivative, n=self._length, axis=-1)[:, :self._size]
        return self._resample(lattice)


class Convolution(_FourierConvolution):
    """Convolve a source with a parametrized kernel in a linear or logarithmic coordinate.

    The operator computes g(t) = integral K(D) f(t - D) dD, with t = x or
    t = ln x. The kernel is sampled on the convolution lattice and multiplied
    by the lattice step, so it acts as a density in t: a kernel that integrates
    to one preserves the integral of the source. No normalization is applied.

    Parameters
    ----------
    kernel : Component
        One-input component K(D, *parameters) of the offset D, in the units of t
        (units of x, or dimensionless for a logarithmic coordinate). Its
        parameters become the operator's parameters, shared by identity. A
        kernel derivative gives analytic Jacobians; otherwise the operator
        differentiates numerically with respect to its own parameters only.
    support : float
        Half-width of the kernel in units of t. Offsets beyond it are treated
        as zero, and the source is evaluated this far beyond the requested range.
    coordinate : {'linear', 'log'}, optional
        Convolution coordinate. Default 'linear'.
    oversample : int, optional
        Lattice points per smallest spacing of the requested coordinates.
        Default 3. The kernel must be resolved by the lattice; use ``LOSVD``
        for velocity kernels narrower than the sampling.
    name : str, optional
        Operator label. Default 'convolution'.

    Examples
    --------
    >>> def gaussian(d, width):
    ...     return np.exp(-0.5*(d/width)**2)/(np.sqrt(2*np.pi)*width)
    >>> kernel = Component(gaussian, {'width': 2.0}, name='gaussian')
    >>> model = source | Convolution(kernel, support=12.0)   # doctest: +SKIP
    """

    def __init__(self, kernel, support, coordinate='linear', oversample=3, name='convolution'):
        from ..component import _Function
        from ..composition import Model
        leaf = kernel.component if isinstance(kernel, Model) and kernel.op is None else kernel
        if not isinstance(leaf, _Function) or leaf.n_inputs != 1:
            raise TypeError('The kernel must be a one-input Component of the offset.')
        if coordinate not in ('linear', 'log'):
            raise ValueError("coordinate must be 'linear' or 'log'.")
        support = float(support)
        if not np.isfinite(support) or support <= 0:
            raise ValueError('support must be a positive finite half-width.')
        self.name = name
        self.kernel = leaf
        self.support = support
        self.coordinate = coordinate
        self._setup(coordinate == 'log', oversample)
        # Share the kernel's live parameters.
        self.param_names = leaf.param_names
        for key in leaf.param_names:
            object.__setattr__(self, key, getattr(leaf, key))

    def _support(self):
        return self.support

    def _offsets(self):
        # Circular kernel positions: 0, step, ..., then negative offsets at the end.
        index = np.arange(self._length)
        index = np.where(index <= self._length//2, index, index - self._length)
        offsets = index*self._step
        inside = np.abs(offsets) <= self.support
        return offsets, inside

    def _transform(self, omega, *parameters):
        # DFT of the sampled kernel: approximates the continuous transform when
        # the kernel is resolved. The reference shift is zero for this operator.
        offsets, inside = self._offsets()
        samples = np.zeros(self._length)
        samples[inside] = self.kernel.evaluate(offsets[inside], *parameters)*self._step
        return fft.rfft(samples)

    def _transform_derivative(self, omega, *parameters):
        if self.kernel.fit_deriv is None:
            return None
        offsets, inside = self._offsets()
        samples = np.zeros((len(parameters), self._length))
        samples[:, inside] = self.kernel.fit_deriv(offsets[inside], *parameters)*self._step
        return fft.rfft(samples, axis=1)
