"""VarPro inside multifit, FittingWithRestarts and joint fits, against TRF and exact solutions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from prism.modeling import Response
from prism.modeling.astro import GaussianLines
from prism.modeling.fitting import Dataset, FittingWithRestarts, TRF, VarPro
from prism.modeling.models import BSpline

X = np.linspace(4800., 5100., 300)


def model(offset=0., fwhm=500.):
    knots = np.r_[[X[0]]*4, 4950., [X[-1]]*4]
    lines = GaussianLines('oiii', name='core', flux=20., offset=offset, fwhm=fwhm,
                          bounds={'flux': (0, None), 'offset': (-600, 600), 'fwhm': (100, 1500)})
    return (BSpline(knots, 3, name='continuum') + lines) | Response.gaussian(X, 2.5)


def cube(shape=(2, 3), seed=4):
    rng = np.random.default_rng(seed)
    values = np.empty((*shape, X.size))
    for index in np.ndindex(shape):
        truth = model(offset=-50. + 30.*index[1], fwhm=350. + 60.*index[0])
        for name in truth.param_names:
            if name.startswith('c'):
                truth.params[name].value = 1.
        values[index] = truth(X) + rng.normal(0., 0.05, X.size)
    return values, np.full_like(values, 0.05)


def test_multifit_serial_and_parallel_agree_with_trf():
    values, error = cube()
    start = model(offset=120., fwhm=800.)
    serial = VarPro().multifit(start.copy(), X, values, yerr=error, nproc=1, progress=False)
    parallel = VarPro().multifit(start.copy(), X, values, yerr=error, nproc=2, progress=False)
    reference = TRF().multifit(start.copy(), X, values, yerr=error, nproc=1, progress=False)
    assert np.all(serial.success) and np.all(parallel.success)
    for name in ('offset_1', 'fwhm_1', 'flux_oiii5007_1'):
        assert_allclose(parallel.params[name].value, serial.params[name].value, rtol=0, atol=1e-8)
        assert_allclose(serial.params[name].value, reference.params[name].value, rtol=1e-4, atol=1e-3)
    assert np.all(np.isfinite(serial.params['offset_1'].std))
    assert np.all(serial.statistics['stat'] <= reference.statistics['stat']*(1 + 1e-8))


def test_restarts_wrap_varpro_for_single_and_cube_fits():
    values, error = cube()
    perturb = {'offset_1': 400., 'fwhm_1': 400.}      # linear fluxes need no perturbation
    single = FittingWithRestarts(VarPro(), perturb=perturb, nrestart=3, seed=1, history=True)
    fitted = single(model=model(offset=120., fwhm=800.), x=X, y=values[0, 0], yerr=error[0, 0])
    plain = VarPro()(model=model(offset=120., fwhm=800.), x=X, y=values[0, 0], yerr=error[0, 0])
    assert fitted.fit_info['success'] and len(fitted.fit_info['restarts']['stat']) == 4
    assert fitted.fit_info['stat'] <= plain.fit_info['stat']*(1 + 1e-8)

    wrapped = FittingWithRestarts(VarPro(), perturb=perturb, nrestart=2, seed=1)
    result = wrapped.multifit(model(offset=120., fwhm=800.), X, values, yerr=error, nproc=1, progress=False)
    assert np.all(result.success)


def two_observations(seed=3):
    """One source seen on two grids with different resolutions and noise."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(4850., 5080., 250)
    truth = model(offset=-20., fwhm=400.).left
    a = Dataset(X, (truth | Response.gaussian(X, 2.5))(X) + rng.normal(0., .05, X.size),
                yerr=np.full(X.size, .05), response=Response.gaussian(X, 2.5))
    b = Dataset(grid, (truth | Response.gaussian(grid, 1.2))(grid) + rng.normal(0., .03, grid.size),
                yerr=np.full(grid.size, .03), response=Response.gaussian(grid, 1.2))
    return a, b


def test_joint_fit_matches_trf_with_one_shared_source():
    a, b = two_observations()
    results = {}
    for fitter in (TRF(), VarPro()):
        source = model(offset=150., fwhm=700.).left        # shared by both observations
        results[type(fitter).__name__] = fitter.jointfit({'a': (source, a), 'b': (source, b)})
    trf, varpro = results['TRF'], results['VarPro']
    assert varpro.fit_info['n_linear'] == 6                 # 5 spline coefficients and 1 flux
    assert varpro.fit_info['stat'] <= trf.fit_info['stat']*(1 + 1e-8)
    for name in trf.params:
        assert_allclose(varpro.params[name].value, trf.params[name].value, rtol=1e-5, atol=1e-4)
        if trf.params[name].std is not None:                # fixed parameters have none
            assert_allclose(varpro.params[name].std, trf.params[name].std, rtol=1e-3)


def test_joint_fit_with_distinct_models_and_affine_links():
    a, b = two_observations()
    results = {}
    for fitter in (TRF(), VarPro()):
        first, second = model(offset=150., fwhm=700.).left, model(offset=150., fwhm=700.).left
        for name in ('offset_1', 'fwhm_1'):
            second.params[name].link = first.params[name]   # same kinematics, independent fluxes
        second.params['flux_oiii5007_1'].link = 0.5*first.params['flux_oiii5007_1']
        results[type(fitter).__name__] = fitter.jointfit({'a': (first, a), 'b': (second, b)})
    trf, varpro = results['TRF'], results['VarPro']
    assert varpro.fit_info['n_linear'] == 11                # 2 x 5 coefficients and 1 free flux
    assert_allclose(varpro.fit_info['stat'], trf.fit_info['stat'], rtol=1e-8)


def test_shared_parameter_is_linear_only_where_every_model_is_linear():
    from prism.modeling.fitting.joint import _JointProblem
    from prism.modeling.fitting.varpro import _joint_linear_names
    a, b = two_observations()
    source = model().left
    lines = source.right                                    # the GaussianLines component
    divided = BSpline(np.r_[[X[0]]*4, [X[-1]]*4], 3, name='ratio') / lines
    problem = _JointProblem({'a': (source, a), 'b': (divided, b)})
    names = _joint_linear_names(problem)
    assert not any('flux' in name for name in names)        # in a denominator in 'b'
    assert sum('c' in name.split(':')[1][:1] for name in names) == 9


def test_joint_penalty_equals_the_extended_linear_system():
    from scipy import optimize
    from prism.modeling.fitting import smoothness
    from prism.modeling.fitting.penalties import _difference_rows
    from prism.modeling.models import Templates
    wave = np.linspace(4800., 5200., 600)
    centers = np.linspace(4850., 5150., 6)
    depths = np.random.default_rng(2).uniform(0.05, 0.5, size=(3, 2, centers.size))
    spectra = np.array([3., 2., 1.])[:, None, None]*(1 - depths @ np.exp(-0.5*((wave - centers[:, None])/3.)**2))
    y = np.tensordot(np.array([[0., 0.3], [1., 0.], [0., 2.]]), spectra, axes=2)
    error = np.full(wave.size, 0.05)
    half = wave.size//2
    source = Templates(wave, spectra, name='ssp')
    delta = 0.2
    fitter = VarPro(penalty=smoothness('ssp', order=1, delta=delta))
    result = fitter.jointfit({'blue': (source, Dataset(wave[:half], y[:half], yerr=error[:half])),
                              'red': (source, Dataset(wave[half:], y[half:], yerr=error[half:]))})

    # Splitting the data changes nothing: the system is the single-fit one.
    columns = spectra.reshape(6, -1).T/error[:, None]
    scale = np.median(np.abs(y/error))/np.median(np.abs(columns))
    design = np.vstack([columns, _difference_rows((3, 2), 1)/(delta*scale)])
    expected = optimize.nnls(design, np.r_[y/error, np.zeros(design.shape[0] - wave.size)])[0]
    weights = np.array([result.params[f'blue:w{k}'].value for k in range(6)])
    assert_allclose(weights, expected, rtol=1e-8, atol=1e-10)


def test_restarts_wrap_a_joint_varpro_fit():
    a, b = two_observations()
    source = model(offset=150., fwhm=700.).left
    plain = VarPro().jointfit({'a': (source, a), 'b': (source, b)})
    wrapped = FittingWithRestarts(VarPro(), perturb={'a:offset_1': 300., 'a:fwhm_1': 300.}, nrestart=2, seed=1)
    result = wrapped.jointfit({'a': (source, a), 'b': (source, b)})
    assert result.fit_info['success']
    assert result.fit_info['stat'] <= plain.fit_info['stat']*(1 + 1e-8)
