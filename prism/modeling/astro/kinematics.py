"""Kinematic operators: Doppler and cosmological shifts and velocity broadening.

Velocities follow the convention of Prism's line profiles,

    lambda_obs = lambda_rest (1 + z) exp(v/c),

so a redshift z and a velocity v scale the spectral axis by s = (1 + z) exp(v/c),
a translation by D = ln(1 + z) + v/c in t = ln(lambda).

``Shift`` and ``Redshift`` translate a whole spectrum by D. ``LOSVD`` convolves
it with a distribution of velocities, using the FFT lattice of
``prism.modeling.operators.Convolution``.

Shifts
------

A redshift z and a velocity v scale the spectral axis by the factor

    s = (1 + z) exp(v/c),

the convention of Prism's line profiles and LOSVD. Wavelength-like axes are
stretched, x_obs = s x; energy-like axes are compressed, x_obs = x/s. In the
logarithmic coordinate t = ln x either case is a translation by
D = ln(1 + z) + v/c,

    t_obs = t + sign D,   sign = +1 (wavelength) or -1 (energy),

so the shifted spectrum is

    g(t) = c(D) f(t - sign D),   c = exp(-sign D) (conserve=True) or 1.

With conserve=True, g is a flux density per unit x and its integral over x
equals that of f, as for an emitted spectrum; transmissions and other factors
are shifted without the factor (conserve=False). Time dilation and luminosity
distance are not applied: they belong to the source normalization.

The source is evaluated once on a lattice uniform in t that covers every shift
allowed by the parameter bounds; each evaluation interpolates it at t - sign D
with four-point Lagrange weights. The derivative with respect to D follows from
the derivative of those weights, so shifts have analytic Jacobians.
"""
import numpy as np
from numpy.polynomial import hermite
from scipy.special import factorial

from ..operators.convolution import _FourierConvolution, _lagrange, _range, _SIGMA_REACH
from ..operators.native import _Operator
from .lines.profiles import C_KMS

__all__ = ['LOSVD', 'Shift', 'Redshift']


class _Shift(_Operator):
    """Lattice, interpolation and derivatives shared by Shift and Redshift.

    Subclasses define ``_translation(parameters)``, returning D = ln s and its
    gradient with respect to the parameters, and ``_translation_range()``.
    """

    def _setup(self, axis, conserve, oversample):
        if axis not in ('wavelength', 'energy'):
            raise ValueError("axis must be 'wavelength' or 'energy'.")
        if isinstance(oversample, bool) or not isinstance(oversample, (int, np.integer)) or oversample < 1:
            raise ValueError('oversample must be a positive integer.')
        self.axis = axis
        self.conserve = bool(conserve)
        self.oversample = int(oversample)
        self._sign = 1. if axis == 'wavelength' else -1.

    def _prepare_grid(self, x):
        x = np.asarray(x, dtype=float).ravel()
        if not np.all(np.isfinite(x)) or np.any(x <= 0):
            raise ValueError('A shift requires finite, positive coordinates.')
        t = np.log(x)
        spacings = np.diff(np.unique(t))
        if spacings.size == 0:
            raise ValueError('A shift requires at least two distinct coordinates.')
        step = spacings.min()/self.oversample

        # Source positions t - sign D for every allowed D, plus the stencil
        # (one point below, two above).
        low, high = sorted(self._sign*np.array(self._translation_range()))
        lower = t.min() - high - 2*step
        size = int(np.ceil((t.max() - low - lower)/step)) + 3

        prepared = self._prepared_copy()
        lattice = lower + step*np.arange(size)
        prepared.x = np.exp(lattice)
        prepared._t = t
        prepared._lower = lower
        prepared._step = step
        prepared._size = size
        return prepared

    def _stencil(self, translation):
        position = (self._t - self._sign*translation - self._lower)/self._step
        below = np.floor(position).astype(int)
        columns = below[:, None] + np.arange(-1, 3)
        if columns.min() < 0 or columns.max() >= self._size:
            raise ValueError('The shift left the range prepared from the parameter bounds.')
        weights, slopes = _lagrange(position - below)
        return columns, weights, slopes

    def _factor(self, translation):
        return np.exp(-self._sign*translation) if self.conserve else 1.

    def apply(self, values, *parameters):
        """Shift source values sampled on ``self.x``; columns are independent spectra."""
        values = np.asarray(values, dtype=float)
        if values.shape[0] != self._size or values.ndim not in (1, 2):
            raise ValueError(f'Shift expects {self._size} samples along the first axis; got {values.shape}.')
        translation, _ = self._translation(parameters)
        columns, weights, _ = self._stencil(translation)
        return self._factor(translation)*np.einsum('nj,nj...->n...', weights, values[columns])

    def derivative(self, values, *parameters):
        """Output derivatives with respect to the shift parameters, (n_parameters, n_out)."""
        values = np.asarray(values, dtype=float)
        translation, gradient = self._translation(parameters)
        columns, weights, slopes = self._stencil(translation)
        samples = values[columns]
        shifted = np.einsum('nj,nj->n', weights, samples)
        # d/dD of the interpolated source: dposition/dD = -sign/step.
        moved = np.einsum('nj,nj->n', slopes, samples)*(-self._sign/self._step)
        factor = self._factor(translation)
        d_translation = factor*moved
        if self.conserve:
            d_translation = d_translation - self._sign*factor*shifted
        return np.outer(gradient, d_translation)


class Shift(_Shift):
    """Shift a spectrum by a velocity and a redshift.

    The spectral axis is scaled by s = (1 + z) exp(v/c): x_obs = s x on a
    wavelength axis, x_obs = x/s on an energy axis. With ``conserve=True`` the
    flux density is divided (wavelength) or multiplied (energy) by s, so the
    integrated flux is preserved; see the module documentation.

    Parameters
    ----------
    offset : float, optional
        Velocity v in km/s, positive away from the observer. Default 0, free,
        with bounds (-2000, 2000): the bounds set the prepared shift range, so
        widen them for faster outflows.
    redshift : float, optional
        Redshift z, fixed by default. Freeing it requires finite bounds.
    axis : {'wavelength', 'energy'}, optional
        Whether coordinates grow (wavelength) or shrink (energy, frequency)
        with the shift. Default 'wavelength'. Coordinates must be positive.
    conserve : bool, optional
        Conserve the integrated flux of a density (default True). Use False
        for transmissions and other multiplicative factors.
    oversample : int, optional
        Lattice points per smallest logarithmic spacing of the requested
        coordinates. Default 3; the interpolation error falls roughly as
        oversample**-4 for smooth spectra.
    name : str, optional
        Operator label. Default 'shift'.

    Notes
    -----
    Use one operator for a combined shift: ``Shift(offset=v, redshift=z)``
    interpolates once, whereas a chain of shifts interpolates at each step.

    Examples
    --------
    >>> outflow = Shift(offset=-5000., axis='energy', conserve=False)  # doctest: +SKIP
    >>> outflow.offset.bounds = (-30000., 0.)                          # doctest: +SKIP
    >>> model = (continuum + emission)*(absorber | outflow)            # doctest: +SKIP
    """

    def __init__(self, offset=0., redshift=0., axis='wavelength', conserve=True, oversample=3,
                 name='shift'):
        self._init_parameters({'offset': offset, 'redshift': redshift}, name)
        self._setup(axis, conserve, oversample)
        self.offset.bounds = (-2000., 2000.)
        self.redshift.fixed = True

    def _translation_range(self):
        offset_min, offset_max = _range(self.offset)
        redshift_min, redshift_max = _range(self.redshift)
        return (np.log1p(redshift_min) + offset_min/C_KMS,
                np.log1p(redshift_max) + offset_max/C_KMS)

    def _translation(self, parameters):
        offset, redshift = parameters
        return np.log1p(redshift) + offset/C_KMS, np.array([1/C_KMS, 1/(1 + redshift)])


class Redshift(_Shift):
    """Redshift a spectrum: the axis is scaled by s = 1 + z.

    The same operation as ``Shift`` with the redshift alone, as XSPEC's
    ``zashift``; see ``Shift`` for the axis and flux conventions.

    Parameters
    ----------
    redshift : float, optional
        Redshift z. Default 0, fixed; freeing it requires finite bounds, which
        set the prepared shift range.
    axis : {'wavelength', 'energy'}, optional
        Default 'wavelength'.
    conserve : bool, optional
        Conserve the integrated flux (default True); False for factors.
    oversample : int, optional
        Lattice points per smallest logarithmic spacing. Default 3.
    name : str, optional
        Operator label. Default 'redshift'.

    Examples
    --------
    >>> model = table | Redshift(0.0619, axis='energy')   # doctest: +SKIP
    """

    def __init__(self, redshift=0., axis='wavelength', conserve=True, oversample=3, name='redshift'):
        self._init_parameters({'redshift': redshift}, name)
        self._setup(axis, conserve, oversample)
        self.redshift.fixed = True

    def _translation_range(self):
        redshift_min, redshift_max = _range(self.redshift)
        return np.log1p(redshift_min), np.log1p(redshift_max)

    def _translation(self, parameters):
        (redshift,) = parameters
        return np.log1p(redshift), np.array([1/(1 + redshift)])


class LOSVD(_FourierConvolution):
    """Broaden a spectrum by a line-of-sight velocity distribution.

    Each element of the source is Doppler shifted by its velocity v,
    lambda_obs = lambda_rest (1 + z) exp(v/c), the convention of Prism's line
    profiles. In t = ln(lambda) this is a translation by
    D = ln(1 + z) + v/c, so the broadened flux density per unit wavelength is

        g(t) = integral L(v) f(t - D_v) exp(-D_v) dv,

    where the factor exp(-D_v) = 1/((1 + z) exp(v/c)) conserves flux. L is the
    Gauss-Hermite expansion of van der Marel & Franx (1993):

        L(v) = exp(-y**2/2)/(sigma sqrt(2 pi)) [1 + sum_n h_n H_n(y)],
        y = (v - offset)/sigma,

    with H_n the Hermite polynomials normalized as H_n^phys(y)/sqrt(n! 2**n).
    The Fourier transform is analytic (Cappellari 2017, eq. 38), with the flux
    factor included by evaluating it at the complex frequency omega - i:

        K(w) = exp(-i w s - (sigma_t w)**2/2) [1 + sum_n h_n (-i)**n H_n(sigma_t w)],
        s = ln(1 + z) + offset/c,  sigma_t = sigma/c,  w = omega - i.

    Parameters
    ----------
    offset : float, optional
        Velocity parameter of the distribution in km/s, relative to
        ``redshift``. Default 0. Default bounds (-2000, 2000).
    sigma : float, optional
        Dispersion parameter in km/s. Default 100. Default bounds (0, 1000).
    moments : int, optional
        Number of Gauss-Hermite moments: 2 gives a Gaussian (offset, sigma);
        larger values add h3 ... h_moments with default bounds (-0.3, 0.3).
        Default 2.
    redshift : float, optional
        Systemic redshift, fixed by default. Use 0 for a rest-frame model
        followed by a redshifted response, or the source redshift to model
        observed wavelengths directly.
    oversample : int, optional
        Lattice points per smallest logarithmic spacing of the requested
        coordinates. Default 3. The interpolation error onto the requested
        coordinates falls roughly as oversample**-3: for a 60 km/s feature
        sampled at 50 km/s it is ~1e-4 of the feature depth at the default.
    name : str, optional
        Operator label. Default 'losvd'.
    **hermite
        Initial values ``h3=...``, ``h4=...`` for moments > 2. Default 0.

    Notes
    -----
    Coordinates must be wavelength-like (proportional to the Doppler factor)
    and positive; their unit is irrelevant. The source is a flux density per
    unit wavelength. The convolution range follows the bounds of ``offset`` and
    ``sigma``, and of ``redshift`` when it is free, so free parameters require
    finite bounds. With h_n = 0 the distribution is a Gaussian, and offset and
    sigma are its mean and standard deviation; otherwise they are expansion
    parameters, not moments. The series integrates to 1 + sqrt(6)/4 h4, so for
    h4 != 0 the operator scales the source flux by that factor; a linear
    amplitude of the source absorbs it, as in pPXF.
    """

    def __init__(self, offset=0., sigma=100., moments=2, redshift=0., oversample=3,
                 name='losvd', **hermite):
        if isinstance(moments, bool) or not isinstance(moments, (int, np.integer)) or moments < 2:
            raise ValueError('moments must be an integer of at least 2.')
        orders = range(3, int(moments) + 1)
        unknown = set(hermite) - {f'h{n}' for n in orders}
        if unknown:
            raise TypeError(f'Unknown Gauss-Hermite parameters for moments={moments}: {sorted(unknown)}.')
        parameters = {'offset': offset, 'sigma': sigma}
        parameters.update({f'h{n}': hermite.get(f'h{n}', 0.) for n in orders})
        parameters['redshift'] = redshift
        self._init_parameters(parameters, name)
        self.moments = int(moments)
        self._setup(True, oversample)

        self.offset.bounds = (-2000., 2000.)
        self.sigma.bounds = (0., 1000.)
        for n in orders:
            getattr(self, f'h{n}').bounds = (-0.3, 0.3)
        self.redshift.fixed = True

        # Coefficients of the normalized Hermite series: (-i)**n / sqrt(n! 2**n).
        n = np.arange(int(moments) + 1)
        self._norm = (-1j)**n/np.sqrt(factorial(n)*2.0**n)

    def _shift_range(self):
        offset_min, offset_max = _range(self.offset)
        redshift_min, redshift_max = _range(self.redshift)
        return (np.log1p(redshift_min) + offset_min/C_KMS,
                np.log1p(redshift_max) + offset_max/C_KMS)

    def _support(self):
        return _SIGMA_REACH*_range(self.sigma)[1]/C_KMS

    def _series(self, hermite_values):
        coefficients = np.zeros(self.moments + 1, dtype=complex)
        coefficients[0] = 1.0
        coefficients[3:] = np.asarray(hermite_values)*self._norm[3:]
        return coefficients

    def _unpack(self, omega, parameters):
        offset, sigma, *hermite_values, redshift = parameters
        shift = np.log1p(redshift) + offset/C_KMS
        width = sigma/C_KMS
        w = omega - 1j          # complex frequency: includes the flux factor exp(-D)
        envelope = np.exp(-1j*w*shift - 0.5*(width*w)**2)
        return shift, width, w, envelope, hermite_values, redshift

    def _transform(self, omega, *parameters):
        _, width, w, envelope, hermite_values, _ = self._unpack(omega, parameters)
        if self.moments == 2:
            return envelope
        return envelope*hermite.hermval(width*w, self._series(hermite_values))

    def _transform_derivative(self, omega, *parameters):
        _, width, w, envelope, hermite_values, redshift = self._unpack(omega, parameters)
        coefficients = self._series(hermite_values)
        series = hermite.hermval(width*w, coefficients)
        slope = hermite.hermval(width*w, hermite.hermder(coefficients)) if self.moments > 2 else 0.
        transform = envelope*series

        d_shift = -1j*w*transform                                # dK/ds
        d_width = envelope*(-width*w**2*series + w*slope)        # dK/d(sigma/c)
        rows = [d_shift/C_KMS, d_width/C_KMS]
        for n in range(3, self.moments + 1):
            unit = np.zeros(self.moments + 1)
            unit[n] = 1.0
            rows.append(envelope*self._norm[n]*hermite.hermval(width*w, unit))
        rows.append(d_shift/(1 + redshift))
        return np.array(rows)
