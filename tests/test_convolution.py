"""Convolution and LOSVD operators against independent numerical references."""

import os
import tempfile

import numpy as np
import pytest
from scipy.integrate import trapezoid

import prism.modeling.fitting as fitting
from prism.modeling import Component, Convolution
from prism.modeling.astro import LOSVD
from prism.modeling.io import load_model

C_KMS = 299792.458


def _absorption(x, depth, center, width):
    """Unit continuum with a Gaussian absorption of `width` in ln(x)."""
    return 1 - depth*np.exp(-0.5*((np.log(x) - np.log(center))/width)**2)


def _absorption_deriv(x, depth, center, width):
    z = (np.log(x) - np.log(center))/width
    g = np.exp(-0.5*z**2)
    return np.array([-g, -depth*g*z/(width*center), -depth*g*z**2/width])


def _source(depth=0.6, width_kms=60.):
    return Component(_absorption, {'depth': depth, 'center': 5000., 'width': width_kms/C_KMS},
                     derivative=_absorption_deriv, name='line')


def _gauss_hermite(v, offset, sigma, h3=0., h4=0.):
    y = (v - offset)/sigma
    H3 = (2*np.sqrt(2)*y**3 - 3*np.sqrt(2)*y)/np.sqrt(6)
    H4 = (4*y**4 - 12*y**2 + 3)/np.sqrt(24)
    return np.exp(-y**2/2)/(sigma*np.sqrt(2*np.pi))*(1 + h3*H3 + h4*H4)


def _direct_losvd(source, x, offset, sigma, h3=0., h4=0., redshift=0.):
    """Direct quadrature of g(lambda) = int L(v) f(lambda/D_v)/D_v dv, D_v = (1+z) exp(v/c)."""
    v = np.linspace(offset - 12*sigma, offset + 12*sigma, 6001)
    weights = _gauss_hermite(v, offset, sigma, h3, h4)*(v[1] - v[0])
    doppler = (1 + redshift)*np.exp(v/C_KMS)
    return np.array([np.sum(weights*source(xi/doppler)/doppler) for xi in x])


@pytest.mark.parametrize('sigma', [8., 40., 250.])
def test_losvd_matches_direct_quadrature(sigma):
    # The source line has sigma = 60 km/s on ~50 km/s pixels; the default lattice
    # step is ~17 km/s, so 8 km/s tests a dispersion below the lattice step.
    # Tolerance: 1e-4 of the unit continuum, ~2e-4 of the line depth.
    source = _source()
    x = np.linspace(4900, 5100, 241)                     # ~0.83 A, ~50 km/s pixels
    model = source | LOSVD(offset=130., sigma=sigma)
    reference = _direct_losvd(source, x, 130., sigma)
    assert np.max(np.abs(model(x) - reference)) < 1e-4


def test_gauss_hermite_moments_and_gaussian_limit():
    source = _source()
    x = np.linspace(4900, 5100, 241)
    gaussian = source | LOSVD(offset=-80., sigma=120.)
    expansion = _source() | LOSVD(offset=-80., sigma=120., moments=4)
    assert np.max(np.abs(gaussian(x) - expansion(x))) < 1e-14

    skewed = _source() | LOSVD(offset=-80., sigma=120., moments=4, h3=0.1, h4=-0.05)
    reference = _direct_losvd(source, x, -80., 120., h3=0.1, h4=-0.05)
    assert np.max(np.abs(skewed(x) - reference)) < 1e-4


def test_losvd_conserves_flux_per_unit_wavelength():
    # The factor 1/D_v makes the integral over wavelength equal to the source
    # integral times the integral of L, for any Doppler distribution and
    # systemic redshift. The Gauss-Hermite series integrates to 1 + sqrt(6)/4 h4
    # (van der Marel & Franx 1993), not to one.
    line = Component(lambda x, a: a*np.exp(-0.5*((x - 5000.)/2.)**2), {'a': 1.0}, name='emission')
    x = np.linspace(4800, 5300, 20001)
    offset, sigma, h3, h4, redshift = 300., 150., 0.08, 0.05, 0.02
    broadened = (line | LOSVD(offset=offset, sigma=sigma, moments=4, h3=h3, h4=h4, redshift=redshift))(x)
    flux = trapezoid(broadened, x)
    assert flux == pytest.approx(trapezoid(line(x), x)*(1 + np.sqrt(6)/4*h4), rel=1e-9)

    # The centroid moves by the mean Doppler factor of the distribution.
    v = np.linspace(offset - 12*sigma, offset + 12*sigma, 20001)
    weights = _gauss_hermite(v, offset, sigma, h3, h4)
    doppler = (1 + redshift)*np.sum(weights*np.exp(v/C_KMS))/np.sum(weights)
    centroid = trapezoid(x*broadened, x)/flux
    assert centroid == pytest.approx(5000.*doppler, rel=1e-9)


def test_convolution_of_gaussians_is_analytic():
    width, kernel_width, center = 1.2, 2.0, 5000.
    line = Component(lambda x, a: a*np.exp(-0.5*((x - center)/width)**2), {'a': 1.0}, name='line')

    def gaussian(d, w):
        return np.exp(-0.5*(d/w)**2)/(np.sqrt(2*np.pi)*w)

    def gaussian_deriv(d, w):
        return np.array([gaussian(d, w)*((d/w)**2 - 1)/w])

    kernel = Component(gaussian, {'w': kernel_width}, derivative=gaussian_deriv, name='kernel')
    x = np.linspace(4970, 5030, 241)
    model = line | Convolution(kernel, support=8*kernel_width)
    total = np.hypot(width, kernel_width)
    expected = width/total*np.exp(-0.5*((x - center)/total)**2)
    assert np.max(np.abs(model(x) - expected)) < 1e-6


def _check_jacobian(model, x, tolerance):
    p = model.parameters
    analytic = model.fit_deriv(x, *p)
    for k, name in enumerate(model.param_names):
        step = 1e-6*max(abs(p[k]), 1e-3)
        values = []
        for factor in (-2, -1, 1, 2):
            q = p.copy()
            q[k] += factor*step
            values.append(model.evaluate(x, *q))
        numeric = (values[0] - 8*values[1] + 8*values[2] - values[3])/(12*step)   # fourth order
        scale = max(np.abs(numeric).max(), 1e-12)
        assert np.max(np.abs(analytic[k] - numeric)) < tolerance*scale, name


def test_losvd_jacobian_includes_source_and_kernel_parameters():
    operator = LOSVD(offset=40., sigma=90., moments=4, h3=0.05, h4=0.02, redshift=0.01)
    operator.redshift.fixed = False
    operator.redshift.bounds = (0.0, 0.02)
    _check_jacobian(_source() | operator, np.linspace(4950, 5150, 301), 1e-6)


def test_convolution_jacobian_numeric_kernel_derivative():
    def box(d, w):
        return np.exp(-0.5*(d/w)**4)
    kernel = Component(box, {'w': 1.5}, name='box')            # no analytic derivative
    model = _source() | Convolution(kernel, support=8., coordinate='linear')
    _check_jacobian(model, np.linspace(4950, 5050, 201), 1e-5)


def test_free_shift_requires_finite_bounds():
    operator = LOSVD()
    operator.offset.bounds = (None, None)
    with pytest.raises(ValueError, match='finite bounds'):
        (_source() | operator)(np.linspace(4950, 5050, 50))
    operator.offset.fixed = True
    (_source() | operator)(np.linspace(4950, 5050, 50))


def test_trf_recovers_kinematics_and_saved_model():
    x = np.linspace(4900, 5100, 400)
    source = _source()
    source.center.fixed = True
    source.width.fixed = True
    model = source | LOSVD(offset=120., sigma=90., moments=4, h3=0.04, h4=-0.03)
    observed = model(x)
    model.offset_1 = 0.
    model.sigma_1 = 150.
    model.h3_1 = 0.
    model.h4_1 = 0.
    result = fitting.TRF()(model, x, observed)
    truth = {'offset_1': 120., 'sigma_1': 90., 'h3_1': 0.04, 'h4_1': -0.03}
    for name, value in truth.items():
        assert result.params[name].value == pytest.approx(value, abs=1e-6)

    with tempfile.TemporaryDirectory() as directory:
        filename = os.path.join(directory, 'losvd.fits')
        result.model.save(filename)
        restored = load_model(filename, components={'line': source})
        assert np.max(np.abs(restored(x) - result.model(x))) < 1e-12
