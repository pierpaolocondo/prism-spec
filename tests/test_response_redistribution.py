"""Independent conservation, boundary and native-grid tests for Gaussian responses."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from astropy.io.misc import yaml
from astropy.modeling.models import Gaussian1D

from prism.modeling import Component, Model, Response
from prism.modeling.operators.response import SIGMA2FWHM, _gaussian_matrix


def edges(x):
    return np.r_[x[0]-(x[1]-x[0])/2, (x[:-1]+x[1:])/2, x[-1]+(x[-1]-x[-2])/2]


def gaussian(x, sigma, xout=None):
    """Response with a Gaussian of standard deviation sigma."""
    return Response.gaussian(x, sigma*SIGMA2FWHM, xout=xout)


def calibration(tmp_path, x, sigma):
    """A saved observed-frame calibration file."""
    filename = tmp_path/'calibration.fits'
    gaussian(x, sigma).save(filename, overwrite=True)
    return filename


@pytest.mark.parametrize('nonuniform', [False, True])
def test_weighted_columns_equal_retained_probability(nonuniform):
    x = np.linspace(-10., 10., 301)
    if nonuniform:
        x = np.r_[np.linspace(-10., 0., 220, endpoint=False), np.linspace(0., 10., 81)]
    sigma = .3 + .08*(x+10)
    matrix = _gaussian_matrix(x, x, sigma)
    bounds = edges(x)
    widths = np.diff(bounds)
    retained = ndtr((bounds[-1]-x)/sigma) - ndtr((bounds[0]-x)/sigma)
    np.testing.assert_allclose(widths @ matrix, widths*retained, atol=3e-15, rtol=2e-13)
    flux = np.exp(-.5*((x-.2)/.4)**2)
    np.testing.assert_allclose(widths @ (matrix @ flux), widths @ (flux*retained), atol=1e-14)


def test_nonuniform_matrix_against_gaussian_quadrature():
    x = np.r_[np.linspace(-5., 0., 35, endpoint=False), np.linspace(0., 5., 16)]
    sigma = .3 + .07*(x+5)
    matrix = _gaussian_matrix(x, x, sigma).toarray()
    bounds = edges(x)
    widths = np.diff(bounds)
    for i,j in [(0,0), (8,11), (34,35), (35,34), (50,48)]:
        probability = quad(lambda value: np.exp(-.5*((value-x[j])/sigma[j])**2)
                            /(np.sqrt(2*np.pi)*sigma[j]), bounds[i], bounds[i+1], epsabs=1e-14)[0]
        np.testing.assert_allclose(matrix[i,j], probability*widths[j]/widths[i], atol=3e-15, rtol=1e-11)


def test_rectangular_response_integrates_a_fine_model_over_data_pixels():
    # Model on grids finer than the data pixels: the response folds and integrates.
    xout = np.arange(4990., 5010.01, 1.25)
    sigma, center, width = .9, 5000.3, .4
    bounds = edges(xout)
    # Exact: continuous convolution of two Gaussians, averaged over each data pixel.
    expected = np.diff(ndtr((bounds - center)/np.hypot(width, sigma)))/np.diff(bounds)
    errors = []
    for oversample in (4, 8, 16):
        x = np.arange(xout[0] - 3*1.25, xout[-1] + 3*1.25 + 1e-9, 1.25/oversample)
        response = gaussian(x, sigma, xout=xout)
        assert response.matrix.shape == (len(xout), len(x))
        fine = edges(x)
        source = np.diff(ndtr((fine - center)/width))/np.diff(fine)
        errors.append(np.abs(response(source) - expected).max()/expected.max())
    # Point-centred model samples: second-order convergence in the fine step.
    assert errors[1] < 1e-3
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4., rtol=.05)
    # In a pipe the source is evaluated on the fine model grid.
    model = Component(lambda x, a: a*np.exp(-.5*((x-center)/width)**2), {'a': 1.}, name='fine')
    np.testing.assert_allclose((model | response)(xout), response(model(x)), rtol=1e-14)


def test_edge_loss_is_not_renormalized():
    x = np.linspace(-5., 5., 201)
    response = gaussian(x, .8)
    bounds = edges(x)
    widths = np.diff(bounds)
    flux = np.zeros(x.size)
    flux[-1] = 1/widths[-1]
    retained = ndtr((bounds[-1]-x[-1])/.8) - ndtr((bounds[0]-x[-1])/.8)
    assert retained < .52
    np.testing.assert_allclose(widths @ response(flux), retained, atol=2e-15)


def test_gaussian_limit_converges_with_sampling():
    errors = []
    for step in [.1, .05, .025]:
        x = np.arange(-10., 10.+step/2, step)
        bounds = edges(x)
        widths = np.diff(bounds)
        source = np.diff(ndtr(bounds/.3))/widths
        expected = np.diff(ndtr(bounds/np.hypot(.3, .8)))/widths
        errors.append(np.max(np.abs(gaussian(x, .8)(source)-expected)))
    assert errors[1] < errors[0]/3.5
    assert errors[2] < errors[1]/3.5


@pytest.mark.parametrize('gaps', [False, True])
def test_window_keeps_all_available_source_contributions(gaps, tmp_path):
    native = np.linspace(-10., 10., 401)
    full = gaussian(native, .6)
    indices = np.arange(190,221)
    if gaps:
        indices = indices[(indices < 201) | (indices > 206)]
    requested = native[indices]
    source = Model.from_astropy(Gaussian1D(2., -.9, .15))
    operator = Response.from_fits(calibration(tmp_path, native, .6), x=requested)
    assert operator.x.size > requested.size
    expected = full(source(native))[indices]
    np.testing.assert_allclose((source | operator)(requested), expected, atol=2e-15, rtol=1e-13)


def test_window_archive_recipe_does_not_grow_on_roundtrip(monkeypatch, tmp_path):
    from prism.modeling.operators import archive
    native = np.linspace(4900., 5100., 501)
    filename = calibration(tmp_path, native, 1.)
    monkeypatch.setattr(archive, '_calibration_path', lambda name: filename)
    requested = native[200:250]/1.1
    model = Model.from_astropy(Gaussian1D(2., requested[0], 1.)) | Response.from_instrument('TEST', requested, redshift=.1)
    original_grid = model.right.x.copy()
    original_flux = model(requested)
    for _ in range(3):
        model = yaml.load(yaml.dump(model))
        np.testing.assert_array_equal(model.right.x, original_grid)
        np.testing.assert_array_equal(model(requested), original_flux)


@pytest.mark.parametrize('fwhm', [0., -1., np.nan, np.inf])
def test_invalid_width_rejected(fwhm):
    with pytest.raises(ValueError, match='FWHM'):
        Response.gaussian(np.arange(5.), fwhm)


def test_width_as_array_or_function_of_the_grid():
    x = np.linspace(4900., 5100., 201)
    resolution = 2000.
    reference = Response.gaussian(x, x/resolution).matrix.toarray()
    np.testing.assert_array_equal(Response.gaussian(x, lambda w: w/resolution).matrix.toarray(), reference)
    with pytest.raises(ValueError):
        Response.gaussian(x, np.ones(5))


@pytest.mark.parametrize('backend', ['scipy', 'sherpa'])
def test_physical_response_fit_against_analytic_convolution(backend, tmp_path):
    from prism.modeling.fitting import TRF, SherpaLM, HAS_SHERPA
    if backend == 'sherpa' and not HAS_SHERPA:
        pytest.skip('Sherpa unavailable')
    native = np.linspace(-8., 8., 401)
    bounds = edges(native)
    widths = np.diff(bounds)
    indices = np.arange(90, 311, 2)
    indices = indices[(indices < 195) | (indices > 205)]
    observed = native[indices]
    # Exact continuous Gaussian convolution integrated over destination bins.
    total = 1.7*.5*np.sqrt(2*np.pi)
    truth = total*np.diff(ndtr((bounds-.2)/np.hypot(.5,.8)))/widths
    source = Model.from_astropy(Gaussian1D(.7, -.4, 1.4, bounds={'amplitude': (.1, 5.), 'stddev': (.1, 3.)}))
    model = source | Response.from_fits(calibration(tmp_path, native, .8), x=observed)
    fitter = TRF(covariance=True) if backend == 'scipy' else SherpaLM(covariance=True)
    fitted = fitter(model, observed, truth[indices], yerr=np.full(len(observed), .02))
    assert fitter.fit_info['success']
    np.testing.assert_allclose(fitted.model.parameters, [1.7, .2, .5], atol=2e-5)
    assert fitter.fit_info['param_cov'].shape == (3, 3)


@pytest.mark.parametrize('shift', [-.02, .02])
def test_offset_sampling_keeps_bracketing_rows_even_for_identity(shift, tmp_path):
    native = np.linspace(-5., 5., 201)
    filename = tmp_path/'identity.fits'
    Response(np.eye(len(native)), native).save(filename)
    requested = native[90:110] + shift
    source = Model.from_astropy(Gaussian1D(2., .2, .3))
    operator = Response.from_fits(filename, x=requested)
    expected = np.interp(requested, native, source(native))
    np.testing.assert_allclose((source | operator)(requested), expected, atol=1e-14)


def test_rest_frame_grid_requires_its_response_redshift(tmp_path):
    native = np.arange(4700.406, 4801., 1.25)
    filename = calibration(tmp_path, native, 1.)
    redshift = .014630
    observed = native[10:40]
    rest = observed/(1+redshift)
    with pytest.raises(ValueError, match='calibration grid'):
        Response.from_fits(filename, x=rest)
    operator = Response.from_fits(filename, x=rest, redshift=redshift)
    expected = gaussian(native, 1.)(np.ones(native.size))[10:40]
    constant = Component(lambda x, a: np.full_like(x,a), {'a':1.}, name='constant')
    np.testing.assert_allclose((constant | operator)(rest), expected, rtol=1e-12)
    # A saved response is already in the model frame: reload it without a redshift.
    saved = tmp_path/'rest.fits'
    operator.save(saved)
    restored = Response.from_fits(saved)
    np.testing.assert_array_equal(restored.matrix.toarray(), operator.matrix.toarray())
    np.testing.assert_array_equal(restored.x, operator.x)
