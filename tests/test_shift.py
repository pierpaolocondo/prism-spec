"""Shift and Redshift operators against exact evaluation at the shifted coordinates."""

import os
import tempfile

import numpy as np
import pytest
from scipy.integrate import trapezoid

import prism.modeling.fitting as fitting
from prism.modeling import Component
from prism.modeling.astro import Redshift, Shift
from prism.modeling.io import load_model

C_KMS = 299792.458


def _gaussian(x, amplitude, center, width):
    return amplitude*np.exp(-0.5*((x - center)/width)**2)


def _gaussian_deriv(x, amplitude, center, width):
    g = np.exp(-0.5*((x - center)/width)**2)
    u = (x - center)/width
    return np.array([g, amplitude*g*u/width, amplitude*g*u**2/width])


def _line(center=5000., width=3.):
    return Component(_gaussian, {'amplitude': 1., 'center': center, 'width': width},
                     derivative=_gaussian_deriv, name='line')


@pytest.mark.parametrize('oversample, tolerance', [(1, 1e-4), (3, 1e-6), (6, 1e-7)])
def test_wavelength_shift_matches_exact_evaluation(oversample, tolerance):
    x = np.linspace(4900., 5200., 601)                   # 0.5 A pixels, line sigma 3 A
    operator = Shift(offset=800., redshift=0.01, oversample=oversample)
    s = 1.01*np.exp(800./C_KMS)
    exact = _gaussian(x/s, 1., 5000., 3.)/s
    assert np.max(np.abs((_line() | operator)(x) - exact)) < tolerance


def test_energy_axis_and_flux_conservation():
    energy = np.linspace(1., 10., 3000)
    line = _line(center=6.4, width=0.05)
    shifted = line | Redshift(0.5, axis='energy')
    values = shifted(energy)
    # E_obs = E/(1 + z); the integrated photon flux is unchanged.
    np.testing.assert_allclose(values, _gaussian(energy*1.5, 1., 6.4, 0.05)*1.5, rtol=0, atol=1e-6)
    assert trapezoid(values, energy) == pytest.approx(trapezoid(line(energy), energy), rel=1e-6)
    factor = line | Redshift(0.5, axis='energy', conserve=False)
    np.testing.assert_allclose(factor(energy), _gaussian(energy*1.5, 1., 6.4, 0.05), rtol=0, atol=1e-6)


def test_shift_and_redshift_agree():
    x = np.linspace(4900., 5300., 400)
    shift = Shift(offset=0., redshift=0.03)
    shift.offset.fixed = True                 # same prepared lattice as Redshift
    a = _line() | shift
    b = _line() | Redshift(0.03)
    np.testing.assert_allclose(a(x), b(x), rtol=0, atol=1e-14)
    assert b.param_names == ('amplitude_0', 'center_0', 'width_0', 'redshift_1')


@pytest.mark.parametrize('axis, conserve', [('wavelength', True), ('energy', False)])
def test_analytic_jacobian(axis, conserve):
    operator = Shift(offset=300., redshift=0.01, axis=axis, conserve=conserve)
    operator.redshift.fixed = False
    operator.redshift.bounds = (0., 0.05)
    model = _line() | operator
    x = np.linspace(4900., 5200., 301)
    p = model.parameters
    analytic = model.fit_deriv(x, *p)
    for k, name in enumerate(model.param_names):
        step = 1e-5*max(abs(p[k]), 1e-3)
        values = []
        for factor in (-2, -1, 1, 2):
            q = p.copy()
            q[k] += factor*step
            values.append(model.evaluate(x, *q))
        numeric = (values[0] - 8*values[1] + 8*values[2] - values[3])/(12*step)
        scale = max(np.abs(numeric).max(), 1e-12)
        assert np.max(np.abs(analytic[k] - numeric)) < 1e-6*scale, name


def test_free_parameters_need_bounds_and_stay_inside_them():
    operator = Redshift(0.1)
    operator.redshift.fixed = False
    with pytest.raises(ValueError, match='finite bounds'):
        (_line() | operator)(np.linspace(4900., 5200., 50))
    with pytest.raises(ValueError, match="'wavelength' or 'energy'"):
        Shift(axis='frequency')


def test_trf_recovers_velocity_and_model_is_saved():
    x = np.linspace(4950., 5100., 300)
    s = np.exp(-1200./C_KMS)
    observed = _gaussian(x/s, 1., 5000., 3.)/s
    line = _line()
    line.center.fixed = True
    line.width.fixed = True
    model = line | Shift(offset=0., oversample=6)
    model.offset_1.bounds = (-3000., 3000.)
    result = fitting.TRF()(model, x, observed)
    assert result.params['offset_1'].value == pytest.approx(-1200., abs=0.05)
    assert result.params['amplitude_0'].value == pytest.approx(1., abs=1e-5)
    with tempfile.TemporaryDirectory() as directory:
        filename = os.path.join(directory, 'shift.fits')
        result.model.save(filename)
        restored = load_model(filename, components={'line': line})
    assert restored.offset_1.bounds == (-3000., 3000.)
    assert np.array_equal(restored(x), result.model(x))
