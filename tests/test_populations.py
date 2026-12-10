"""Stellar population grids, weight summaries and smoothness penalties."""

import numpy as np
import pytest
from astropy.io import fits
from scipy import optimize

from prism.modeling.astro import LOSVD
from prism.modeling.fitting import SeparableTRF, smoothness
from prism.modeling.fitting.penalties import _difference_rows
from prism.modeling.astro import SSPGrid, StellarPopulations, ssp
from prism.modeling.models import Templates

C_KMS = 299792.458


def _grid():
    """Three ages x two metallicities of absorption-line spectra, linearly independent."""
    wave = np.linspace(4800., 5200., 600)
    ages, metals = np.array([0.1, 1., 10.]), np.array([-0.5, 0.])
    centers = np.linspace(4850., 5150., 6)
    depths = np.random.default_rng(2).uniform(0.05, 0.5, size=(3, 2, centers.size))
    lines = np.exp(-0.5*((wave - centers[:, None])/3.)**2)               # (n_line, n_wave)
    brightness = (3. - np.log10(ages/0.1))[:, None, None]               # young populations brighter
    spectra = brightness*(1 - depths @ lines)
    mass = np.array([[0.9, 0.9], [0.7, 0.7], [0.6, 0.55]])
    return SSPGrid(wave, spectra, {'age': ages, 'metal': metals}, mass=mass, fwhm=2.5)


def test_difference_rows_match_the_unit_step_operators():
    np.testing.assert_array_equal(_difference_rows((3,), 1), [[1, -1, 0], [0, 1, -1]])
    np.testing.assert_array_equal(_difference_rows((3,), 2), [[1, -2, 1]])
    laplacian = _difference_rows((3, 3), 2)
    centre = laplacian[np.argmin(laplacian, axis=1) == 4]
    np.testing.assert_array_equal(centre, [[0, 1, 0, 1, -4, 1, 0, 1, 0]])
    assert _difference_rows((2, 3), 1).shape == (3 + 4, 6)
    with pytest.raises(ValueError, match='order'):
        smoothness('ssp', 1., order=3)
    with pytest.raises(ValueError, match='delta'):
        smoothness('ssp', delta=0.)


def test_penalty_extends_the_linear_system_exactly():
    grid = _grid()
    x = grid.wave
    truth = np.array([[0., 0.3], [1., 0.], [0., 2.]])
    y = np.tensordot(truth, grid.spectra, axes=2)
    error = np.full(x.size, 0.05)
    model = Templates(x, grid.spectra, name='ssp')
    delta = 0.2
    fitter = SeparableTRF(penalty=smoothness(model, order=1, delta=delta))
    result = fitter(model, x, y, yerr=error)

    # Typical weight: median weighted data over median weighted template value.
    columns = grid.spectra.reshape(6, -1).T/error[:, None]
    scale = np.median(np.abs(y/error))/np.median(np.abs(columns))
    assert fitter.fit_info['penalty_scales'] == [pytest.approx(scale)]
    design = np.vstack([columns, _difference_rows((3, 2), 1)/(delta*scale)])
    expected = optimize.nnls(design, np.r_[y/error, np.zeros(design.shape[0] - x.size)])[0]
    np.testing.assert_allclose(result.model['ssp'].weights.ravel(), expected, rtol=1e-8, atol=1e-10)
    residual = (np.tensordot(result.model['ssp'].weights, grid.spectra, axes=2) - y)/error
    assert fitter.fit_info['stat'] == pytest.approx(residual @ residual)
    rows = _difference_rows((3, 2), 1) @ expected/(delta*scale)
    assert fitter.fit_info['penalty'] == pytest.approx(rows @ rows)

    # A loose penalty leaves the exact solution unchanged.
    loose = SeparableTRF(penalty=smoothness('ssp', delta=1e8))(Templates(x, grid.spectra, name='ssp'), x, y, yerr=error)
    np.testing.assert_allclose(loose.model['ssp'].weights, truth, atol=1e-8)


def test_penalty_with_kinematics_and_its_requirements():
    grid = _grid()
    x = grid.wave
    truth = ssp(grid, offset=40., sigma=90.)
    truth.parameters = np.r_[np.linspace(0.2, 1.2, 6), 40., 90., 0.]
    y = truth(x)
    model = ssp(grid, offset=0., sigma=150.)
    model.offset_1.bounds = (-300., 300.)
    model.sigma_1.bounds = (20., 300.)
    plain = SeparableTRF()(model.copy(), x, y, yerr=np.full(x.size, 1e-3))
    fitter = SeparableTRF(penalty=smoothness('ssp', delta=0.5))
    smooth = fitter(model.copy(), x, y, yerr=np.full(x.size, 1e-3))
    assert plain.params['sigma_1'].value == pytest.approx(90., abs=1e-4)
    assert smooth.params['sigma_1'].value == pytest.approx(90., abs=0.5)
    assert fitter.fit_info['penalty'] > 0 and fitter.fit_info['outer_jacobian'] == 'analytic'
    assert np.isfinite(smooth.params['sigma_1'].std)

    model.w0_0.fixed = True
    with pytest.raises(ValueError, match='not a free linear parameter'):
        SeparableTRF(penalty=smoothness('ssp', 1.))(model, x, y, yerr=np.full(x.size, 1e-3))


def test_ssp_grid_selection_and_ppxf_files(tmp_path):
    grid = _grid()
    assert grid.shape == (3, 2)
    small = grid.select(wave=(4900., 5100.), age=(0.5, 20.))
    assert small.shape == (2, 2) and small.spectra.shape == (2, 2, small.wave.size)
    np.testing.assert_array_equal(small.mass, grid.mass[1:])
    assert small.wave.min() >= 4900. and small.wave.max() <= 5100.
    with pytest.raises(ValueError, match='Unknown axes'):
        grid.select(alpha=(0., 1.))
    with pytest.raises(ValueError, match='spectra must have shape'):
        SSPGrid(grid.wave, grid.spectra[..., :-1], grid.axes)

    filename = tmp_path/'library.npz'
    np.savez(filename, templates=np.moveaxis(grid.spectra, -1, 0), lam=grid.wave, ages=grid.axes['age'],
             metals=grid.axes['metal'], masses=grid.mass, fwhm=np.full(grid.wave.size, 2.5))
    loaded = SSPGrid.from_ppxf(filename)
    np.testing.assert_array_equal(loaded.spectra, grid.spectra)
    assert list(loaded.axes) == ['age', 'metal']


def test_ssp_model_and_weight_grid():
    grid = _grid()
    model = ssp(grid, redshift=0.01, sigma=80.)
    reference = Templates(grid.wave, grid.spectra) | LOSVD(sigma=80., redshift=0.01)
    reference.parameters = model.parameters
    x = grid.wave[100:-100]*1.01
    np.testing.assert_allclose(model(x), reference(x))
    assert model['ssp'].weights.shape == (3, 2)
    model.w3_0 = 5.
    assert model['ssp'].weights[1, 1] == 5.


def test_population_summaries_follow_their_definitions(tmp_path):
    grid = _grid()
    weights = np.array([[1., 0.], [0., 3.], [2., 0.]])
    pops = StellarPopulations(grid, weights, window=(4950., 5050.))
    log_age = np.log10(grid.axes['age'])
    assert pops.mean('age', log=True) == pytest.approx((1*log_age[0] + 3*log_age[1] + 2*log_age[2])/6)
    assert pops.mean('metal') == pytest.approx((1*-0.5 + 3*0. + 2*-0.5)/6)

    band = (grid.wave >= 4950.) & (grid.wave <= 5050.)
    light = weights*grid.spectra[..., band].mean(axis=-1)
    assert pops.mean('metal', 'light') == pytest.approx(np.sum(light*grid.axes['metal'])/light.sum())
    assert pops.mass_to_light() == pytest.approx(np.sum(weights*grid.mass)/light.sum())

    edges, rate = pops.sfh()
    assert edges.size == 4 and np.all(np.diff(edges) > 0)
    assert np.sum(rate*np.diff(edges)*1e9) == pytest.approx(weights.sum())

    # Leading axes broadcast: maps of populations.
    maps = StellarPopulations(grid, np.stack([weights, 2*weights]), window=(4950., 5050.))
    np.testing.assert_allclose(maps.mean('age', log=True), pops.mean('age', log=True))
    np.testing.assert_allclose(maps.mass.sum(axis=(-2, -1)), np.array([1, 2])*pops.mass.sum())

    maps.save(tmp_path/'pops.fits')
    with fits.open(tmp_path/'pops.fits') as hdus:
        names = [hdu.name for hdu in hdus]
        for name in ('FORMED', 'GRID', 'MASS', 'LOGAGE_MW', 'LOGAGE_LW', 'METAL_MW', 'METAL_LW', 'ML'):
            assert name in names
        np.testing.assert_allclose(hdus['LOGAGE_MW'].data, maps.mean('age', log=True) + 9)
        assert len(hdus['GRID'].data) == 6

    with pytest.raises(ValueError, match='grid shape'):
        StellarPopulations(grid, np.ones(5))
    with pytest.raises(ValueError, match='window'):
        StellarPopulations(grid, weights).light


def test_automatic_delta_reaches_the_chi2_tolerance():
    grid = _grid()
    x = grid.wave
    truth = ssp(grid, offset=40., sigma=90.)
    truth.parameters = np.r_[1., 0., 0., 1.5, 0.2, 0., 40., 90., 0.]   # not smooth on the grid
    error = np.full(x.size, 0.02)
    y = truth(x) + np.random.default_rng(4).normal(0., 0.02, x.size)
    model = ssp(grid, sigma=150.)
    model.offset_1.bounds = (-300., 300.)
    model.sigma_1.bounds = (20., 300.)

    plain = SeparableTRF()
    plain(model.copy(), x, y, yerr=error)
    chi2_0, n = plain.fit_info['stat'], x.size
    limit = chi2_0*(1 + np.sqrt(2*n)/n)

    automatic = SeparableTRF(penalty=smoothness('ssp', delta='auto'))
    automatic(model.copy(), x, y, yerr=error)
    delta = automatic.fit_info['deltas'][0]
    assert isinstance(delta, float)
    assert chi2_0 <= automatic.fit_info['stat'] <= limit*(1 + 1e-9)
    assert automatic.fit_info['penalty'] > 0

    # The bisection stops within 0.05 dex of the boundary: slightly stronger fails.
    stronger = SeparableTRF(penalty=smoothness('ssp', delta=delta*10**-0.06))
    stronger(model.copy(), x, y, yerr=error)
    assert stronger.fit_info['stat'] > limit
    with pytest.raises(ValueError, match="'auto'"):
        smoothness('ssp', delta='fast')
