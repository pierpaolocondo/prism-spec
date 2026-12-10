"""Variable projection with templates, operators and bounded linear blocks."""

import numpy as np
import pytest

from prism.modeling import Component
from prism.modeling.astro import LOSVD
from prism.modeling.fitting import SeparableTRF, TRF
from prism.modeling.fitting.evaluation import _CompositeEvaluation
from prism.modeling.models import BSpline, Templates

C_KMS = 299792.458


def _stellar_problem(noise=0.0, seed=0):
    """Six absorption-line templates with distinct line depths, broadened by a LOSVD."""
    x = np.linspace(4800., 5200., 900)                         # ~27 km/s pixels
    centers = np.array([4861., 4920., 5015., 5040., 5100., 5170.])
    depths = np.random.default_rng(1).uniform(0.05, 0.6, size=(6, centers.size))
    templates = 1 - np.sum(depths[:, :, None]*np.exp(
        -0.5*((np.log(x)[None, None] - np.log(centers)[None, :, None])/(40./C_KMS))**2), axis=1)
    weights = np.array([0.7, 0., 1.6, 0., 0.3, 0.])           # three templates absent
    truth = Templates(x, templates) | LOSVD(offset=85., sigma=140.)
    truth.parameters = np.r_[weights, 85., 140., 0.]
    y = truth(x)
    error = np.full_like(x, max(noise, 1e-3))
    if noise:
        y = y + np.random.default_rng(seed).normal(0., noise, x.size)
    model = Templates(x, templates) | LOSVD(offset=-150., sigma=250.)
    model.offset_1.bounds = (-500., 500.)
    model.sigma_1.bounds = (10., 500.)
    return x, y, error, model, weights


def test_recovers_kinematics_and_non_negative_weights_from_a_distant_start():
    x, y, error, model, weights = _stellar_problem()
    fitter = SeparableTRF()
    result = fitter(model, x, y, yerr=error)
    assert fitter.fit_info['n_linear'] == 6 and fitter.fit_info['n_nonlinear'] == 2
    assert fitter.fit_info['outer_jacobian'] == 'analytic'
    assert result.params['offset_1'].value == pytest.approx(85., abs=1e-5)
    assert result.params['sigma_1'].value == pytest.approx(140., abs=1e-5)
    fitted = np.array([result.params[f'w{k}_0'].value for k in range(6)])
    np.testing.assert_allclose(fitted, weights, atol=1e-7)
    assert np.all(fitted >= 0)
    # Weights at zero are held at their bound: no variance.
    for k in np.flatnonzero(weights == 0):
        assert result.params[f'w{k}_0'].std == 0.


def test_reaches_the_trf_minimum_with_noise():
    x, y, error, model, _ = _stellar_problem(noise=0.01, seed=4)
    separable = SeparableTRF()
    result = separable(model, x, y, yerr=error)
    start = model.copy()
    start.parameters = result.model.parameters      # polish with plain TRF from the separable solution
    plain = TRF()
    polished = plain(start, x, y, yerr=error)
    assert separable.fit_info['stat'] == pytest.approx(plain.fit_info['stat'], rel=1e-9)
    for name in ('offset_1', 'sigma_1'):
        assert result.params[name].value == pytest.approx(polished.params[name].value, abs=1e-4)
        assert result.params[name].std == pytest.approx(polished.params[name].std, rel=0.05)


def test_bilinear_product_needs_an_explicit_linear_block():
    x, y, error, model, _ = _stellar_problem()
    knots = np.r_[[4800.]*3, np.linspace(4800., 5200., 4), [5200.]*3]
    product = BSpline(knots) * model
    with pytest.raises(ValueError, match='bilinear'):
        SeparableTRF()(product, x, y, yerr=error)
    # Solving the template weights leaves the spline coefficients non-linear; their
    # scale is degenerate with the weights, so fix one coefficient as convention.
    product.c0_0.fixed = True
    fitter = SeparableTRF(linear_params=[f'w{k}_1' for k in range(6)])
    result = fitter(product, x, y, yerr=error)
    assert fitter.fit_info['n_linear'] == 6
    assert result.params['offset_2'].value == pytest.approx(85., abs=1e-4)


def test_row_subsets_match_the_full_jacobian():
    x, _, _, model, _ = _stellar_problem()
    line = Component(lambda x, a, c: a*np.exp(-0.5*((x - c)/3.)**2), {'a': 0.2, 'c': 4990.},
                     derivative=lambda x, a, c: np.array([np.exp(-0.5*((x - c)/3.)**2),
                                                          a*np.exp(-0.5*((x - c)/3.)**2)*(x - c)/9.]),
                     name='line', linear_params='a')
    expression = model*BSpline(np.r_[[4800.]*4, [5000.], [5200.]*4]) + line
    for name in expression.param_names:
        if name.startswith('c') and name.endswith('_2'):
            expression.params[name].value = 1.1
    evaluation = _CompositeEvaluation(expression, x[::3])
    parameters = expression.parameters
    full = evaluation.fit_deriv(parameters)
    rng = np.random.default_rng(2)
    for _ in range(5):
        rows = rng.random(parameters.size) < 0.4
        subset = evaluation.fit_deriv(parameters, rows)
        np.testing.assert_array_equal(subset[rows], full[rows])
        assert not subset[~rows].any()
