"""Line fluxes and amplitudes are declared linear, so separable fitters solve them exactly."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from astropy import units as u

from prism.modeling import Response
from prism.modeling.astro import BalmerContinuum, GaussianLines, LineSet, LorentzianLines, VoigtLines, fe, nlr
from prism.modeling.astro.lines.profiles import gaussian
from prism.modeling.fitting import TRF, SeparableTRF
from prism.modeling.io import load_model
from prism.modeling.models import BSpline

TABLE = {'name': ['a', 'a', 'b'], 'position': [5000., 5010., 5100.]*u.AA, 'weight': [1., .5, 1.]}


def custom(**kwargs):
    return LineSet(gaussian, TABLE, shared={'sigma': 2.},
                   parameters={'a': {'amplitude': 1.}, 'b': {'amplitude': 2.}}, name='custom', **kwargs)


def affine(model, x):
    """Largest violation of f(p + q) - f(p) = f(q) - f(0) over the linear parameters."""
    names = model.linear_params
    def at(values):
        for name, value in zip(names, values):
            model.params[name].value = value
        return model(x)
    rng = np.random.default_rng(3)
    p, q = rng.uniform(.5, 2., (2, len(names)))
    return np.max(np.abs(at(p + q) - at(p) - at(q) + at(0*p)))/np.max(np.abs(at(p)))


def test_builtin_profiles_declare_their_scale():
    assert GaussianLines('oiii', name='o3').linear_params == ('flux_oiii5007',)
    window = (4000, 7000)
    amplitude = LorentzianLines('hydrogen', normalization='amplitude', amplitude=1., window=window, name='h')
    assert amplitude.linear_params == tuple(n for n in amplitude.param_names if n.startswith('amp_'))
    assert VoigtLines('oiii', name='v').linear_params == ('flux_oiii5007',)
    for preset in (nlr(), fe()):
        assert preset.linear_params == tuple(n for n in preset.param_names if n.startswith('flux_'))
    assert BalmerContinuum().linear_params == ('amplitude',)


def test_custom_profiles_declare_linearity_explicitly():
    assert custom().linear_params == ()           # a plain function promises nothing
    assert custom(linear_params='amplitude').linear_params == ('amp_a', 'amp_b')
    shared = LineSet(gaussian, TABLE, shared={'sigma': 2., 'amplitude': 1.},
                     parameters={'a': {}, 'b': {}}, name='shared', linear_params=['amplitude'])
    assert shared.linear_params == ('amplitude',)
    for wrong in ('center', 'width'):
        with pytest.raises(ValueError, match='linear_params'):
            custom(linear_params=wrong)


def test_declared_parameters_are_affine():
    x = np.linspace(4800., 7000., 800)
    lines = (GaussianLines('hydrogen', window=(4800, 7000), name='h', fwhm=2000.)
             + LorentzianLines('oiii', name='o3') + VoigtLines('oiii', name='v', offset=-300.))
    assert affine(lines | Response.gaussian(x, 2.5), x) < 1e-12
    assert affine(custom(linear_params='amplitude'), x) < 1e-12
    assert affine(BalmerContinuum(temperature=12000., tau=.5), np.linspace(3000., 3646., 50)) < 1e-12


def test_separable_fit_of_continuum_and_lines_matches_trf():
    x = np.linspace(4800., 5100., 600)
    knots = np.r_[[x[0]]*4, 4950., [x[-1]]*4]

    def model():
        lines = GaussianLines('hydrogen', window=(4800, 5100), name='h', flux=50., offset=30., fwhm=1500.,
                              bounds={'flux': (0, None), 'offset': (-500, 500), 'fwhm': (300, 3000)})
        narrow = GaussianLines('oiii', name='o3', flux=20., offset=-40., fwhm=400.,
                               bounds={'flux': (0, None), 'offset': (-500, 500), 'fwhm': (100, 1000)})
        return (BSpline(knots, 3, name='continuum') + lines + narrow) | Response.gaussian(x, 2.5)

    truth = model()
    for name, value in zip(truth.param_names, truth.parameters):
        if name.startswith('c'):
            truth.params[name].value = 1. + 0.001*(len(name) % 3)
    rng = np.random.default_rng(5)
    yerr = np.full(x.size, 0.02)
    y = truth(x) + rng.normal(0., yerr)

    start = model()
    start.params['offset_1'].value, start.params['fwhm_1'].value = 150., 1000.
    start.params['offset_2'].value, start.params['fwhm_2'].value = 50., 600.
    assert len(start.linear_params) == 7           # 5 spline coefficients and 2 line fluxes

    reference = TRF()(model=start.copy(), x=x, y=y, yerr=yerr)
    separable = SeparableTRF()(model=start.copy(), x=x, y=y, yerr=yerr)
    assert separable.fit_info['stat'] <= reference.fit_info['stat']*(1 + 1e-8)
    for name in ('offset_1', 'fwhm_1', 'offset_2', 'fwhm_2', 'flux_oiii5007_2'):
        assert_allclose(separable.params[name].value, reference.params[name].value, rtol=1e-4, atol=1e-3)


def test_saved_lines_keep_their_linear_parameters(tmp_path):
    model = GaussianLines('oiii', name='o3') + custom(linear_params='amplitude') + BalmerContinuum()
    model.save(tmp_path/'model.fits')
    restored = load_model(tmp_path/'model.fits', components={'custom': custom()})
    assert restored.linear_params == model.linear_params
