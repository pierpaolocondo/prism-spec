"""Templates component and the structural linear-parameter declaration."""

import os
import tempfile

import numpy as np
import pytest

from prism.modeling import Component
from prism.modeling.astro import LOSVD
from prism.modeling.io import load_model
from prism.modeling.models import BSpline, Templates


def _library(shape=(2, 3), n=400, seed=0):
    x = np.linspace(4000., 6000., n)
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(5, 40, size=shape)
    templates = 1 + 0.3*np.sin(x/frequencies[..., None])
    return x, templates


def test_combination_follows_c_order_of_leading_axes():
    x, templates = _library()
    model = Templates(x, templates)
    weights = np.arange(1., 7.)
    model.parameters = weights
    expected = np.tensordot(weights.reshape(2, 3), templates, axes=2)
    assert np.allclose(model(x), expected, rtol=0, atol=1e-13)
    # Off-grid coordinates use linear interpolation of each template, as FixedTemplate.
    xi = np.linspace(4100., 5900., 137)
    interpolated = np.array([np.interp(xi, x, t) for t in templates.reshape(-1, x.size)])
    assert np.allclose(model(xi), weights @ interpolated, rtol=0, atol=1e-13)


def test_weights_are_non_negative_linear_parameters():
    x, templates = _library()
    model = Templates(x, templates, w2=0.5)
    assert model.param_names == tuple(f'w{k}' for k in range(6))
    assert model.linear_params == model.param_names
    assert model.w2.value == 0.5 and model.w0.value == 1.
    assert all(model.params[name].bounds == (0., None) for name in model.param_names)
    # The derivative with respect to wk is template k.
    jacobian = model.fit_deriv(x, *model.parameters)
    assert np.allclose(jacobian, templates.reshape(6, -1))


@pytest.mark.parametrize('bad', [np.ones(400), np.ones((3, 399)), np.full((2, 400), np.nan)])
def test_rejects_invalid_libraries(bad):
    x = np.linspace(4000., 6000., 400)
    with pytest.raises(ValueError):
        Templates(x, bad)
    with pytest.raises(TypeError, match='Unknown template weights'):
        Templates(x, np.ones((2, 400)), w5=1.)


def test_linear_params_follow_expression_structure():
    x, templates = _library()
    knots = np.r_[[4000.]*3, np.linspace(4000., 6000., 4), [6000.]*3]
    stars = Templates(x, templates) | LOSVD()
    spline = BSpline(knots)
    amplitude = Component(lambda x, a: a*np.ones_like(x), {'a': 1.}, name='offset', linear_params='a')

    weights = tuple(f'w{k}_0' for k in range(6))
    assert stars.linear_params == weights                       # operators keep their source linear
    assert (stars + amplitude).linear_params == weights + ('a_2',)
    assert (stars/spline).linear_params == weights              # denominators are non-linear
    assert (stars**2).linear_params == ()
    with pytest.raises(ValueError, match='bilinear'):
        (spline*stars).linear_params

    # Fixed coefficients are constants: the product is then linear in the weights.
    for name in spline.param_names:
        spline.params[name].fixed = True
    assert (spline*stars).linear_params == tuple(f'w{k}_1' for k in range(6))
    assert (2*stars).linear_params == tuple(f'w{k}_1' for k in range(6))


def test_component_declaration_is_checked_and_saved():
    with pytest.raises(ValueError, match='Unknown linear'):
        Component(lambda x, a: a*x, {'a': 1.}, name='line', linear_params=('b',))
    x, templates = _library(shape=(3,))
    line = Component(lambda x, a, c: a*np.exp(-0.5*((x - c)/10.)**2), {'a': 1., 'c': 5000.},
                     name='line', linear_params='a')
    model = Templates(x, templates, w1=2.) + line
    model.w0_0.bounds = (0.1, 5.)
    with tempfile.TemporaryDirectory() as directory:
        filename = os.path.join(directory, 'templates.fits')
        model.save(filename)
        restored = load_model(filename, components={'line': line})
    assert restored.linear_params == ('w0_0', 'w1_0', 'w2_0', 'a_1')
    assert restored.w0_0.bounds == (0.1, 5.)
    assert np.array_equal(restored(x), model(x))
