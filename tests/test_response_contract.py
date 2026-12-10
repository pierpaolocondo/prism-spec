"""Scientific and storage contracts for spectral responses."""

import numpy as np
import pytest
from astropy.io.misc import yaml
from astropy.modeling.models import Gaussian1D
from scipy.sparse import csr_matrix

from prism.modeling import Model, Response
from prism.modeling.operators.response import SIGMA2FWHM
from operator_helpers import Gain


def source(*parameters):
    return Model.from_astropy(Gaussian1D(*parameters))


def test_response_fits_roundtrip_is_lossless(tmp_path):
    x = np.linspace(4990., 5010., 151)
    response = Response.gaussian(x, .6*SIGMA2FWHM)
    target = tmp_path/'response.fits'
    response.save(target)
    restored = Response.from_fits(target)
    np.testing.assert_array_equal(restored.x, x)
    np.testing.assert_array_equal(restored.matrix.toarray(), response.matrix.toarray())


def test_requested_points_are_sampled_on_each_preparation():
    native = np.linspace(-5., 5., 51)
    response = Response(np.eye(len(native)), native)
    values = np.exp(-native**2)
    observed = np.array([-2.03, .26, 1.47])
    first = response._prepare_grid(observed)
    observed += .31
    second = response._prepare_grid(observed)
    np.testing.assert_allclose(first.apply(values), np.interp(observed-.31, native, values), atol=1e-15)
    np.testing.assert_allclose(second.apply(values), np.interp(observed, native, values), atol=1e-15)
    np.testing.assert_allclose(response._prepare_grid([-9., 9.]).apply(values), 0.)


@pytest.mark.parametrize('grid', [[1., 1.], [2., 1.], [1., np.nan], [[1., 2.]], []])
def test_invalid_native_grid_is_rejected(grid):
    with pytest.raises(ValueError, match='grid'):
        Response(np.eye(2), grid)


def test_response_owns_its_grids_and_validates_matrix():
    grid = np.arange(3.)
    response = Response(np.eye(3), grid)
    grid[0] = -100
    np.testing.assert_array_equal(response.x, np.arange(3.))
    assert response.xout is response.x
    with pytest.raises(ValueError, match='shape'):
        Response(np.ones((3, 2)), np.arange(3.))
    with pytest.raises(ValueError, match='finite'):
        Response(np.array([[1., np.inf], [0., 1.]]), np.arange(2.))
    rectangular = Response(np.ones((2, 3)), np.arange(3.), [0.5, 1.5])
    assert rectangular.matrix.shape == (2, 3)


def test_off_grid_jacobian_matches_independent_finite_difference():
    native = np.linspace(-8., 8., 201)
    response = Response.gaussian(native, .4*SIGMA2FWHM)
    model = (source(2., -.3, .7) + source(.5, 1.2, 1.3)) | response
    observed = np.r_[-9., native[4:-4:3] + .013, 9.]
    parameters = np.array(model.parameters)
    jacobian = model.fit_deriv(observed, *parameters)
    for i in range(len(parameters)):
        plus, minus = parameters.copy(), parameters.copy()
        plus[i] += 1e-5
        minus[i] -= 1e-5
        numerical = (model.evaluate(observed, *plus) - model.evaluate(observed, *minus))/2e-5
        np.testing.assert_allclose(jacobian[i], numerical, rtol=2e-7, atol=1e-9)


def test_response_is_a_unit_preserving_operator():
    import astropy.units as u
    matrix = np.array([[.8, .2], [.3, .7]])
    response = Response(matrix, [1., 2.])
    values = np.array([[2., 4.], [3., 5.]])*u.Jy
    actual = response(values)
    assert actual.unit == u.Jy
    np.testing.assert_allclose(actual.value, matrix @ values.value)
    np.testing.assert_allclose(response(values[:, 0]).value, matrix @ values.value[:, 0])
    with pytest.raises(ValueError, match='model samples'):
        response(np.ones(3))


def test_fixed_response_uses_prepared_evaluation():
    from prism.modeling.fitting.evaluation import _ModelEvaluation
    x = np.linspace(-4., 4., 51)
    matrix = csr_matrix(np.diag(np.linspace(.5, 1., len(x))))
    model = source(2., .1, .8) | Response(matrix, x)
    evaluation = _ModelEvaluation(model, x)
    assert evaluation.stateless
    parameters = np.array([3., -.2, 1.1])
    expected = matrix @ (3*np.exp(-.5*((x+.2)/1.1)**2))
    np.testing.assert_allclose(evaluation(parameters), expected, rtol=1e-14)


def test_direct_response_yaml_roundtrip_preserves_operator():
    native = np.linspace(-8., 8., 71)
    response = Response.gaussian(native, .4*SIGMA2FWHM, name='custom_lsf')
    model = source(2., -.3, .7) | response
    restored = yaml.load(yaml.dump(model))
    assert restored.right.name == 'custom_lsf'
    np.testing.assert_array_equal(restored.right.matrix.toarray(), response.matrix.toarray())
    np.testing.assert_array_equal(restored(native), model(native))


def test_instrument_recipe_is_stored_and_verified(monkeypatch, tmp_path):
    from prism.modeling.operators import archive
    native = np.linspace(-8., 8., 71)
    filename = tmp_path/'calibration.fits'
    Response.gaussian(native, .4*SIGMA2FWHM).save(filename)
    monkeypatch.setattr(archive, '_calibration_path', lambda name: filename)
    operator = Response.from_instrument('TEST', native[10:60])
    assert operator.recipe == {'type': 'instrument', 'instrument': 'TEST', 'redshift': 0.}
    model = source() | operator
    text = yaml.dump(model)
    assert '_operator:' not in text      # the recipe, not the matrix, is saved
    np.testing.assert_array_equal(yaml.load(text)(native[10:60]), model(native[10:60]))
    # A changed calibration is detected through the stored fingerprint.
    Response.gaussian(native, .5*SIGMA2FWHM).save(filename, overwrite=True)
    with pytest.raises(ValueError, match='differs'):
        yaml.load(text)


def test_direct_response_model_fits_roundtrip(tmp_path):
    from prism.modeling.io import model_to_fits, load_model
    native = np.linspace(-6., 6., 51)
    model = source(2., -.3, .7) | Response.gaussian(native, .4*SIGMA2FWHM)
    target = tmp_path/'model.fits'
    model_to_fits(model, target)
    restored = load_model(target)
    np.testing.assert_array_equal(restored(native), model(native))
    observed = native[::3] + .02
    np.testing.assert_array_equal(restored(observed), model(observed))


def test_parameter_dependent_operator_is_not_frozen():
    from prism.modeling.fitting import TRF
    from prism.modeling.fitting.evaluation import _ModelEvaluation
    x = np.linspace(-4., 4., 81)
    fixed = Gaussian1D(2., .2, .8, fixed={'amplitude': True, 'mean': True, 'stddev': True})
    model = Model.from_astropy(fixed) | Gain(np.eye(len(x)), x, gain=.5)
    y = 6*np.exp(-.5*((x-.2)/.8)**2)
    fitted = TRF()(model, x, y)
    np.testing.assert_allclose(fitted.model.gain_1.value, 3., atol=1e-9)


@pytest.mark.parametrize('recipe', [{'type': 'direct'}, {'type': 'unsupported'},
                                     {'type': 'instrument', 'instrument': 'prism-no-such-calibration'}])
def test_response_load_never_substitutes_unconvolved_source(recipe):
    mapping = {'_source': Gaussian1D(2., 0., 1.), '_recipe': recipe, '_wave': [-1., 0., 1.]}
    serialized = '!prism.LinearOperatorPipe\n' + yaml.dump(mapping)
    with pytest.raises((ValueError, FileNotFoundError, KeyError)):
        yaml.load(serialized)


def test_unsaveable_operator_fails_without_writing_partial_model(tmp_path):
    x = np.linspace(-2, 2, 21)
    model = source() | Gain(np.eye(len(x)), x)
    target = tmp_path/'unsupported.fits'
    with pytest.raises(ValueError, match='reconstruction rule'):
        model.save(target)
    assert not target.exists()
