"""Tabulated: multilinear interpolation on a parameter grid and OGIP table models."""

import os
import tempfile

import numpy as np
import pytest
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator

from prism.modeling.fitting import SeparableTRF, TRF
from prism.modeling.io import load_model
from prism.modeling.models import BSpline, Tabulated

X = np.linspace(1., 10., 120)
A = np.array([0., 1., 3., 6.])                 # linear axis
Q = np.array([1., 3., 10., 30., 100.])         # logarithmic axis


def _bilinear(a, q):
    """Spectra exactly reproduced by the interpolation: linear in a and in ln q."""
    return 1 + 0.2*a*np.sin(X) + 0.1*np.log(q)*np.cos(X/2) + 0.01*a*np.log(q)


def _table():
    return np.array([[_bilinear(a, q) for q in Q] for a in A])


def _derivative(leaf, parameters, step=1e-5):
    rows = []
    for i in range(len(parameters)):
        delta = np.zeros(len(parameters))
        delta[i] = step*max(1., abs(parameters[i]))
        f = [leaf.evaluate(X, *(parameters+k*delta)) for k in (-2, -1, 1, 2)]
        rows.append((f[0] - 8*f[1] + 8*f[2] - f[3])/(12*delta[i]))
    return np.array(rows)


def test_matches_nodes_and_scipy_between_them():
    spectra = np.random.default_rng(2).uniform(0.5, 2., (A.size, Q.size, X.size))
    model = Tabulated(X, spectra, {'a': A, 'q': Q}, log=('q',), norm=2., name='t')
    assert model.param_names == ('a', 'q', 'norm')
    assert model.linear_params == ('norm',)
    assert model.a.bounds == (0., 6.) and model.q.bounds == (1., 100.)
    model.a.value, model.q.value = 3., 30.
    assert np.array_equal(model(X), 2*spectra[2, 3])
    reference = RegularGridInterpolator((A, np.log(Q)), spectra)
    for a, q in [(0.4, 1.7), (2.2, 55.), (5.9, 99.)]:
        model.a.value, model.q.value = a, q
        np.testing.assert_allclose(model(X), 2*reference((a, np.log(q))), rtol=0, atol=1e-14)


@pytest.mark.parametrize('transform', [None, 'exp'])
def test_analytic_jacobian(transform):
    spectra = np.random.default_rng(3).uniform(0.1, 1., (A.size, Q.size, X.size))
    model = Tabulated(X, spectra, {'a': A, 'q': Q}, log=('q',), transform=transform)
    parameters = np.array([2.2, 7.3, 1.6])
    jacobian = model.component._jacobian(X, *parameters)
    numeric = _derivative(model.component, parameters)
    np.testing.assert_allclose(jacobian, numeric, rtol=0, atol=1e-8*np.abs(numeric).max())


def test_exponential_and_multiplicative_forms():
    tau = _table()
    model = Tabulated(X, tau, {'a': A, 'q': Q}, log=('q',), norm=None, transform='exp', a=1.5, q=5.)
    assert model.param_names == ('a', 'q') and model.linear_params == ()
    np.testing.assert_allclose(model(X), np.exp(-_bilinear(1.5, 5.)), rtol=1e-13)


def test_rejects_extrapolation_and_invalid_tables():
    model = Tabulated(X, _table(), {'a': A, 'q': Q}, log=('q',))
    model.a.value = 7.
    with pytest.raises(ValueError, match='outside the table range'):
        model(X)
    with pytest.raises(ValueError, match='shape'):
        Tabulated(X, _table()[:, :2], {'a': A, 'q': Q})
    with pytest.raises(ValueError, match='positive'):
        Tabulated(X, _table(), {'a': A, 'q': Q}, log=('a',))
    with pytest.raises(ValueError, match='identifier'):
        Tabulated(X, _table(), {'a': A, 'norm': Q})


def test_fits_recover_continuous_parameters():
    truth = Tabulated(X, _table(), {'a': A, 'q': Q}, log=('q',), norm=3., a=2.37, q=17.4)
    rng = np.random.default_rng(5)
    error = np.full(X.size, 1e-3)
    y = truth(X)
    for fitter in (TRF(), SeparableTRF()):
        model = Tabulated(X, _table(), {'a': A, 'q': Q}, log=('q',))
        result = fitter(model, X, y, yerr=error)
        assert result.params['a'].value == pytest.approx(2.37, abs=1e-6)
        assert result.params['q'].value == pytest.approx(17.4, rel=1e-6)
        assert result.params['norm'].value == pytest.approx(3., rel=1e-8)
    # With noise both fitters reach the same minimum.
    noisy = y + rng.normal(0., 0.05, X.size)
    fits_ = [fitter(Tabulated(X, _table(), {'a': A, 'q': Q}, log=('q',)), X, noisy,
                    yerr=np.full(X.size, 0.05)) for fitter in (TRF(), SeparableTRF())]
    for name in ('a', 'q', 'norm'):
        assert fits_[0].params[name].value == pytest.approx(fits_[1].params[name].value, rel=1e-5)


def test_saved_and_restored_with_composition():
    table = Tabulated(X, _table(), {'a': A, 'q': Q}, log=('q',), name='wind', a=1.2, q=40.)
    table.q.fixed = True
    knots = np.r_[[X[0]]*4, 5.5, [X[-1]]*4]
    model = table + BSpline(knots, degree=3, name='cont')
    with tempfile.TemporaryDirectory() as directory:
        filename = os.path.join(directory, 'table.fits')
        model.save(filename)
        restored = load_model(filename)
    assert restored.param_names == model.param_names
    assert restored.q_0.fixed and restored.a_0.bounds == (0., 6.)
    assert np.array_equal(restored(X), model(X))


def _write_ogip(filename, additive):
    """Minimal OGIP table: records deliberately out of order, one frozen log axis."""
    lo, hi = X[:-1], X[1:]
    centres = 0.5*(lo + hi)
    names, axes, methods = ['Ax', 'log(Q)'], [A, Q], [0, 1]
    columns = [fits.Column(name='NAME', format='12A', array=names),
               fits.Column(name='METHOD', format='J', array=methods),
               fits.Column(name='INITIAL', format='E', array=[1., 10.]),
               fits.Column(name='DELTA', format='E', array=[0.01, -1.]),
               fits.Column(name='MINIMUM', format='E', array=[0., 1.]),
               fits.Column(name='BOTTOM', format='E', array=[0., 1.]),
               fits.Column(name='TOP', format='E', array=[6., 100.]),
               fits.Column(name='MAXIMUM', format='E', array=[6., 100.]),
               fits.Column(name='NUMBVALS', format='J', array=[A.size, Q.size]),
               fits.Column(name='VALUE', format=f'{Q.size}E',
                           array=[np.pad(A, (0, Q.size - A.size)), Q])]
    parameters = fits.BinTableHDU.from_columns(columns, name='PARAMETERS')
    parameters.header['NINTPARM'] = 2
    parameters.header['NADDPARM'] = 0
    energies = fits.BinTableHDU.from_columns([fits.Column(name='ENERG_LO', format='D', array=lo),
                                              fits.Column(name='ENERG_HI', format='D', array=hi)],
                                             name='ENERGIES')
    nodes = [(a, q) for a in A for q in Q][::-1]
    density = np.array([np.interp(centres, X, _bilinear(a, q)) for a, q in nodes])
    values = density*(hi - lo) if additive else density
    spectra = fits.BinTableHDU.from_columns(
        [fits.Column(name='PARAMVAL', format='2E', array=np.array(nodes)),
         fits.Column(name='INTPSPEC', format=f'{lo.size}E', array=values)], name='SPECTRA')
    primary = fits.PrimaryHDU()
    primary.header.update(HDUCLAS1='XSPEC TABLE MODEL', MODLNAME='demo', ADDMODEL=additive)
    fits.HDUList([primary, parameters, energies, spectra]).writeto(filename)
    return centres


@pytest.mark.parametrize('additive', [True, False])
def test_reads_ogip_tables(additive):
    with tempfile.TemporaryDirectory() as directory:
        filename = os.path.join(directory, 'table.fits')
        centres = _write_ogip(filename, additive)
        model = Tabulated.from_ogip(filename)
        assert Tabulated.from_xspec == Tabulated.from_ogip
    assert model.name == 'demo'
    assert model.param_names == (('ax', 'log_q_', 'norm') if additive else ('ax', 'log_q_'))
    assert model.log_q_.fixed and model.log_q_.value == pytest.approx(10.)
    assert model.ax.value == 1.
    model.ax.value, model.log_q_.value = 2.5, 17.
    # Spectra are stored in float32; additive ones come back as densities per unit x.
    expected = np.interp(centres, X, _bilinear(2.5, 17.))
    np.testing.assert_allclose(model(centres), expected, rtol=1e-6)
