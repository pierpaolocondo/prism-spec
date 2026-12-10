"""AGN emission: packaged line-set presets and the Balmer bound-free continuum.

Line presets
------------
Native line components seeded from Prism's packaged AGN transition tables.

Normalization follows GaussianLines: flux by default, or explicit amplitude.
Weights multiply the selected template scale once; shared velocities use km/s.
The optical Fe II weights match published atomic intensity ratios; flux mode
expresses them directly. Explicit amplitude mode reproduces the historical
FANTASY computational convention, which used the same numbers as peak ratios.

Balmer continuum
----------------
Native Balmer bound-free continuum in rest-frame wavelength density F_lambda.
"""
from pathlib import Path

import numpy as np

from ..component import Component, _Function
from ..composition import Model
from .lines import GaussianLines

__all__ = ['nlr', 'blr', 'fe', 'fe_uv', 'balmer', 'BalmerContinuum', 'BALMER_EDGE']


def _from_builtin(files, *, name, dirpath=None, **kwargs):
    files = [files] if isinstance(files, str) else files
    sources = ([Path(dirpath)/filename for filename in files] if dirpath is not None
               else [Path(filename).stem for filename in files])
    return GaussianLines(sources, name=name, **kwargs)


def nlr(name='nlr', dirpath=None, **kwargs):
    """Create a native narrow-line-region component from ``narrow_basic.ecsv``.

    Keyword arguments set normalization, flux or amplitude, shared offset/FWHM
    (km/s), redshift, instrumental FWHM and bounds. The active scale bounds
    apply to every template; redshift starts fixed. Preset names use the configured directory then packaged defaults.
    Pass window=(min, max) to select rest positions explicitly.
    """
    return _from_builtin('narrow_basic.ecsv', name=name, dirpath=dirpath, **kwargs)


def blr(name='blr', dirpath=None, **kwargs):
    """Create a native broad-line component from hydrogen and helium tables.

    Positions and relative weights come from the tables; templates have separate
    scale parameters and one shared offset and width in km/s. See ``nlr`` for the
    initialization options. Redshift starts fixed.
    """
    return _from_builtin(['hydrogen.ecsv', 'helium.ecsv'], name=name, dirpath=dirpath, **kwargs)


def fe(name='fe', dirpath=None, **kwargs):
    """Create the optical Fe II component from ``feII_model.ecsv``.

    The returned native LineSet shares kinematics across the tabulated
    multiplets. Each template retains its own scale. Use normalization="amplitude" to
    reproduce the historical FANTASY peak convention. See ``nlr`` for scale,
    width, instrumental broadening and bounds options.
    """
    return _from_builtin('feII_model.ecsv', name=name, dirpath=dirpath, **kwargs)


def fe_uv(name='fe_uv', dirpath=None, **kwargs):
    """Create the native UV Fe II component from ``uvfe.ecsv``.

    Original weights were peak multipliers; choose normalization="amplitude"
    for the original template. Flux mode uses integrated-flux ratios. Kinematics are
    shared within this component. See ``nlr`` for initialization, instrumental
    broadening and parameter-bound options.
    """
    return _from_builtin('uvfe.ecsv', name=name, dirpath=dirpath, **kwargs)


def balmer(name='balmer', dirpath=None, **kwargs):
    """Create the native Balmer-series component from ``balmer.ecsv``.

    The tabulated transitions preserve their relative weights and template
    membership, with common kinematics. See ``nlr`` for initialization,
    instrumental broadening and parameter-bound options.
    """
    return _from_builtin('balmer.ecsv', name=name, dirpath=dirpath, **kwargs)


BALMER_EDGE = 3646.0  # Rest-frame Angstrom.
_HC_OVER_K = 1.4387768775039338e8  # h*c/k_B in Angstrom K (SI definitions).


class _Balmer(_Function):
    def __init__(self, amplitude, temperature, tau, name):
        self._init_parameters(dict(amplitude=amplitude, temperature=temperature, tau=tau), name)
        self.amplitude.bounds = (0., None)
        self.temperature.bounds = (5000., 50000.)
        self.tau.bounds = (0., None)
        self.linear_params = ('amplitude',)     # F = amplitude * shape(T, tau)
        self._derivative = self._jacobian
        self.fit_deriv = self._jacobian

    @staticmethod
    def _shape(x, temperature, tau):
        if hasattr(x, 'unit'):
            raise TypeError('Use numeric rest-frame wavelengths in Angstrom.')
        x = np.asarray(x, dtype=float)
        if not np.isfinite(x).all() or np.any(x <= 0):
            raise ValueError('Wavelengths must be finite and positive.')
        if not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(tau) or tau < 0:
            raise ValueError('temperature must be positive and tau nonnegative.')
        active = x <= BALMER_EDGE
        wavelength = x[active]
        ratio = wavelength/BALMER_EDGE
        exponent = _HC_OVER_K/(wavelength*temperature)
        edge_exponent = _HC_OVER_K/(BALMER_EDGE*temperature)
        # B_lambda ∝ lambda^-5 / (exp(hc/lambda kT)-1).
        # Evaluate the ratio in log space, including the Wien tail safely.
        log_denominator = exponent+np.log(-np.expm1(-exponent))
        log_edge = edge_exponent+np.log(-np.expm1(-edge_exponent))
        planck = np.exp(-5*np.log(ratio)+log_edge-log_denominator)
        optical_scale = ratio**3
        if tau == 0:
            optical = optical_scale  # Continuous optically thin normalized limit.
        else:
            optical = -np.expm1(-tau*optical_scale)/(-np.expm1(-tau))
        return active, planck, optical, optical_scale, exponent, edge_exponent

    def evaluate(self, x, amplitude, temperature, tau):
        active, planck, optical, _, _, _ = self._shape(x, temperature, tau)
        values = np.zeros(np.shape(x))
        values[active] = amplitude*planck*optical
        return values

    def _jacobian(self, x, amplitude, temperature, tau):
        active, planck, optical, scale, exponent, edge = self._shape(x, temperature, tau)
        shape = planck*optical
        dlog_planck = (exponent/(-np.expm1(-exponent))-edge/(-np.expm1(-edge)))/temperature
        if tau < 1e-4:
            # Derivative of the thin-limit expansion; avoids subtracting 1/tau terms.
            doptical = scale*((1-scale)/2+tau*(2*scale**2-3*scale+1)/6)
        else:
            denominator = -np.expm1(-tau)
            doptical = (scale*np.exp(-tau*scale)-optical*np.exp(-tau))/denominator
        derivative = np.zeros((3, len(x)))
        derivative[:, active] = np.array([shape, amplitude*shape*dlog_planck, amplitude*planck*doptical])
        return derivative


class BalmerContinuum(Component):
    """Balmer bound-free F_lambda, normalized to its blue-side edge value.

    Parameters
    ----------
    amplitude : float, optional
        F_lambda at 3646 Angstrom from the blue side, in the chosen density units.
    temperature : float, optional
        Electron temperature in Kelvin, default 10000; default fit bounds 5000–50000.
    tau : float, optional
        Nonnegative edge optical depth, default 1. Zero uses the normalized thin limit.
    name : str, optional
        Component label, default 'balmer_continuum'.

    Notes
    -----
    Numeric x is rest-frame wavelength in Angstrom. The spectrum is zero above
    the edge. Its shape is B_lambda(T)*(1-exp(-tau*(lambda/3646)^3)), normalized
    at the edge. High-order Balmer lines are separate components. This is an
    intentional change from the previous B_nu shape and normalization.
    """
    def __init__(self, amplitude=1., temperature=10000., tau=1., name='balmer_continuum'):
        leaf = _Balmer(amplitude, temperature, tau, name)
        leaf._model_class = type(self)
        Model.__init__(self, component=leaf)

# TODO: Support frequency coordinates with a consistent F_nu normalization.
