import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.interpolate import BSpline as ScipyBSpline
from astropy import units as u
from astropy.modeling.models import BlackBody
from prism.modeling import Model
from prism.modeling.models import BSpline, FixedTemplate
from prism.modeling.astro import BalmerContinuum
from prism.modeling.fitting import TRF, FitResult
from prism.modeling.fitting.evaluation import _ModelEvaluation


def test_native_spline_values_derivatives_and_fit():
    x = np.linspace(0, 10, 129)
    knots = np.r_[[0]*3, np.linspace(0, 10, 6), [10]*3]
    coefficients = np.linspace(.5, 2, len(knots)-4)
    model = BSpline(knots, **{f'c{i}': c for i, c in enumerate(coefficients)})
    assert isinstance(model, Model)
    assert_allclose(model(x), ScipyBSpline(knots, coefficients, 3)(x))
    evaluation = _ModelEvaluation(model, x)
    assert_allclose(evaluation.fit_deriv(model.parameters), ScipyBSpline.design_matrix(x, knots, 3).toarray().T)
    fitted = TRF()(BSpline(knots), x, model(x))
    assert_allclose(fitted.model(x), model(x), atol=1e-8)


@pytest.mark.parametrize('tau', [0, 1e-7, .1, 1, 100])
def test_balmer_flambda_reference_and_edge(tau):
    x = np.array([100., 1500., 2500., 3500., 3646., 4000.])
    model = BalmerContinuum(amplitude=3, temperature=15000, tau=tau)
    wave = x[:-1]*u.AA
    blackbody = BlackBody(temperature=15000*u.K)
    planck = blackbody(wave).to_value(u.erg/u.s/u.cm**2/u.AA/u.sr,
                                    equivalencies=u.spectral_density(wave))
    scale = (x[:-1]/3646)**3
    optical = scale if tau == 0 else -np.expm1(-tau*scale)/-np.expm1(-tau)
    assert_allclose(model(x)[:-1], 3*planck/planck[-1]*optical, rtol=2e-12)
    assert model(x)[-2] == pytest.approx(3)
    assert model(x)[-1] == 0
    assert np.isfinite(model(x)).all()


@pytest.mark.parametrize('tau', [0, 1e-7, .1, 1, 100])
def test_balmer_analytic_derivatives(tau):
    model = BalmerContinuum(amplitude=3, temperature=15000, tau=tau)
    x = np.array([1000., 2500., 3646., 4000.])
    leaf = model.component
    parameters = model.parameters.copy()
    analytic = leaf.fit_deriv(x, *parameters)
    for i, step in enumerate([1e-5, .1, 1e-6]):
        upper = parameters.copy(); upper[i] += step
        lower = parameters.copy(); lower[i] -= step
        if i == 2 and tau < step:
            numeric = (leaf.evaluate(x, *upper)-leaf.evaluate(x, *parameters))/step
        else:
            numeric = (leaf.evaluate(x, *upper)-leaf.evaluate(x, *lower))/(2*step)
        assert_allclose(analytic[i], numeric, rtol=3e-5, atol=2e-9)


@pytest.mark.parametrize('kind', ['template', 'spline', 'balmer'])
def test_builtin_session_roundtrip(kind, tmp_path):
    x = np.linspace(3000, 3700, 40)
    if kind == 'template':
        model = FixedTemplate(x, 1+np.sin(x/100))*BSpline([3000]*4+[3700]*4)
    elif kind == 'spline':
        model = BSpline([3000]*4+[3700]*4, c0=2)
        model.c1.link = 2*model.c0
    else:
        model = BalmerContinuum(amplitude=2, temperature=14000, tau=.5)
        model.temperature.fixed = True
    result = TRF()(model, x, model(x), yerr=np.full(len(x), .01))
    path = tmp_path/'fit.fits'
    result.save(path)
    restored = FitResult.load(path)
    assert_allclose(restored.model(x), result.model(x), rtol=1e-12)
    assert_allclose(restored.model.parameters, result.model.parameters)


def test_explicit_numeric_units_and_template_domain():
    with pytest.raises(TypeError, match='numeric'):
        FixedTemplate(np.arange(3)*u.AA, np.ones(3))
    with pytest.raises(TypeError):
        BSpline([0]*4+[1]*4, c0=1*u.Jy)
    template = FixedTemplate([1, 2, 3], [2, 4, 6])
    assert_allclose(template([0, 1.5, 4]), [0, 3, 0])
    with pytest.raises(ValueError):
        FixedTemplate([1, 1, 3], [2, 4, 6])
