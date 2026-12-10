"""Fixed responses: independent projection, persistence and failures."""
from pathlib import Path
import shutil
import numpy as np
import pytest
from astropy.io import fits
from astropy.modeling.models import Gaussian1D
from scipy.sparse import csr_matrix
from prism.modeling import Model, Response
from prism.modeling.operators.response import SIGMA2FWHM
from operator_helpers import Gain
from prism.modeling.fitting import TRF, SherpaLM, HAS_SHERPA
from prism.modeling.io import load_model


def G(*parameters, **options):
    return Model.from_astropy(Gaussian1D(*parameters, **options))


def rectangular():
    x = np.linspace(-3, 3, 63)
    xout = np.arange(21.)
    matrix = np.zeros((21, 63))
    for row in range(21):
        matrix[row, 3*row:3*row+3] = 1/3
    return x, xout, matrix


@pytest.mark.parametrize('backend', [TRF, pytest.param(SherpaLM,
    marks=pytest.mark.skipif(not HAS_SHERPA, reason='Sherpa unavailable'))])
def test_rectangular_projection_derivatives_and_known_input_fit(backend):
    x, xout, matrix = rectangular()
    operator = Response(matrix, x, xout)
    model = G(1., -.4, 1.2, bounds={'stddev': (.2, 2.)}) | operator
    truth = matrix @ (2.7*np.exp(-.5*((x-.2)/.6)**2))
    np.testing.assert_allclose(model(xout), matrix @ np.exp(-.5*((x+.4)/1.2)**2))
    jac = model.fit_deriv(xout, *model.parameters)
    for i in range(3):
        plus, minus = model.parameters.copy(), model.parameters.copy()
        plus[i] += 1e-6
        minus[i] -= 1e-6
        np.testing.assert_allclose(jac[i], (model.evaluate(xout,*plus)-model.evaluate(xout,*minus))/2e-6,
                                   rtol=1e-6, atol=1e-8)
    fitted = backend()(model, xout, truth, inplace=False)
    np.testing.assert_allclose(fitted.parameters, [2.7, .2, .6], atol=1e-5)


def test_rectangular_grids_and_values_roundtrip_in_storage(tmp_path):
    x, xout, matrix = rectangular()
    op = Response(csr_matrix(matrix), x, xout)
    target = tmp_path/'operator.fits'
    op.save(target)
    loaded = Response.from_fits(target)
    np.testing.assert_array_equal(loaded.x, x)
    np.testing.assert_array_equal(loaded.xout, xout)
    np.testing.assert_array_equal(loaded.matrix.toarray(), matrix)
    values = np.column_stack([np.exp(-x*x), x*x])
    np.testing.assert_allclose(loaded(values), matrix @ values)
    model = G(2., .2, .6) | loaded
    np.testing.assert_allclose(model(xout), matrix @ (2*np.exp(-.5*((x-.2)/.6)**2)))


def test_session_resource_is_relative_portable_and_shared(tmp_path):
    directory = tmp_path/'bundle';directory.mkdir()
    x = np.linspace(-3, 3, 61)
    op = Response(np.eye(len(x)), x)
    model = G(2., .2, .6) | op
    target = directory/'fit.fits'
    model.save(target, operator_file='response.fits')
    model.save(directory/'second.fits', operator_file='response.fits')
    assert len(list(directory.glob('response*.fits'))) == 1
    with fits.open(target) as hdus:
        definition = hdus['MODEL_DEF'].data['YAML'][0]
        assert 'response.fits' in definition
        assert str(directory) not in definition
        assert '_matrix' not in definition
    moved = tmp_path/'moved';shutil.move(str(directory), moved)
    restored = load_model(moved/'fit.fits')
    np.testing.assert_array_equal(restored(x), model(x))
    assert type(restored.right) is type(op)


def test_default_resource_name_and_rectangular_session(tmp_path):
    x,xout,matrix = rectangular()
    model = G(2.,.1,.8) | Response(matrix, x, xout)
    path = tmp_path/'session.fits';model.save(path)
    files = list(tmp_path.glob('session_operator*.fits'))
    assert len(files) == 1
    np.testing.assert_array_equal(load_model(path)(xout), model(xout))
    files[0].unlink()
    with pytest.raises(FileNotFoundError):load_model(path)


def test_modified_resource_is_rejected(tmp_path):
    x = np.linspace(-2, 2, 21)
    model = G() | Response(np.eye(len(x)), x)
    path = tmp_path/'session.fits';model.save(path, operator_file='op.fits')
    Response(2*np.eye(len(x)), x).save(tmp_path/'op.fits', overwrite=True)
    with pytest.raises(ValueError,match='differs from the saved session'):load_model(path)
    with pytest.raises(FileExistsError,match='different content'):
        model.save(path, operator_file='op.fits',overwrite=True)


def test_failed_session_write_keeps_old_session_and_resources(tmp_path, monkeypatch):
    x = np.linspace(-2, 2, 21)
    op = Response(np.eye(len(x)),x)
    path = tmp_path/'session.fits';(G()|op).save(path)
    original = path.read_bytes();resources = set(tmp_path.glob('session_operator*.fits'))
    native = fits.HDUList.writeto
    def fail_session(self, *args, **kwargs):
        if self[0].header.get('FORMAT') != 'PRISMLIN':raise OSError('forced session write failure')
        return native(self,*args,**kwargs)
    monkeypatch.setattr(fits.HDUList,'writeto',fail_session)
    changed = G() | Response(2*np.eye(len(x)),x)
    with pytest.raises(OSError,match='forced'):changed.save(path,overwrite=True)
    assert path.read_bytes() == original
    assert set(tmp_path.glob('session_operator*.fits')) == resources


def test_dynamic_operator_is_not_saved_as_frozen_snapshot(tmp_path):
    model = G() | Gain(np.eye(3), np.arange(3.))
    with pytest.raises(ValueError,match='reconstruction rule'):model.save(tmp_path/'dynamic.fits')
    assert not list(tmp_path.iterdir())


def test_multiple_resources_are_unique_and_rebuilt(tmp_path):
    x = np.linspace(-3,3,31)
    a = G(2.,-.5,.6) | Response(np.eye(len(x)),x)
    b = G(1.,.8,.9) | Response(2*np.eye(len(x)),x)
    model = a+b
    path = tmp_path/'sum.fits';model.save(path)
    assert len(list(tmp_path.glob('sum_operator*.fits'))) == 2
    np.testing.assert_array_equal(load_model(path)(x),model(x))
    with pytest.raises(ValueError,match='exactly one'):model.save(tmp_path/'bad.fits',operator_file='one.fits')


def test_output_subset_and_jacobian_columns_use_common_sampling():
    x, xout, matrix = rectangular()
    operator = Response(matrix, x, xout)
    source = G(2., .1, .8)
    model = source | operator
    selected = xout[2:-2:2]+.07
    native = matrix @ source(x)
    np.testing.assert_allclose(model(selected), np.interp(selected, xout, native))
    from prism.modeling.fitting.evaluation import _ModelEvaluation
    prepared = _ModelEvaluation(model, selected)
    assert prepared.stateless
    np.testing.assert_array_equal(prepared(model.parameters), model(selected))
    np.testing.assert_allclose(prepared.fit_deriv(model.parameters),model.fit_deriv(selected,*model.parameters))


def test_resource_reuse_preserves_session_specific_operator_name(tmp_path):
    x = np.linspace(-2,2,21)
    for name in ['alpha','beta']:
        model = G() | Response(np.eye(len(x)),x,name=name)
        path = tmp_path/(name+'.fits');model.save(path,operator_file='shared.fits')
        assert load_model(path).right.name == name
    assert len(list(tmp_path.glob('shared*.fits'))) == 1


def test_cube_and_individual_spectrum_store_the_same_operator(tmp_path):
    x = np.linspace(-3,3,61)
    initial = G(.8,0.,.7,fixed={'mean': True,'stddev': True})
    model = initial | Response(np.eye(len(x)),x)
    data = np.array([2.,3.])[:,None]*np.exp(-.5*(x/.7)**2)
    result = TRF(covariance=True).multifit(model,x,data,progress=False)
    result.save(tmp_path/'cube.fits',operator_file='response.fits')
    np.testing.assert_array_equal(load_model(tmp_path/'cube.fits').right.matrix.toarray(),np.eye(len(x)))
    path = tmp_path/'spectrum.fits';result[1].save(path,operator_file='response.fits')
    loaded = load_model(path)
    np.testing.assert_allclose(loaded.parameters,result[1].model.parameters)
    assert loaded.left.amplitude.value == pytest.approx(3.)
    np.testing.assert_allclose(loaded._param_cov,result[1].model._param_cov,equal_nan=True)
    np.testing.assert_array_equal(loaded._fit_indices,result[1].model._fit_indices)


def test_corrupt_operator_checksum_is_rejected(tmp_path):
    path = tmp_path/'operator.fits'
    Response(np.eye(3), np.arange(3.)).save(path)
    with fits.open(path) as hdus:
        position = hdus['DATA'].fileinfo()['datLoc']
    with path.open('r+b') as stream:
        stream.seek(position);first=stream.read(1);stream.seek(position);stream.write(bytes([first[0]^1]))
    with pytest.raises(ValueError,match='checksum'):Response.from_fits(path)


def test_archive_recipe_is_verified_and_can_be_snapshotted(tmp_path, monkeypatch):
    from prism.modeling.operators import archive
    x = np.linspace(-3.,3.,61)
    calibration = tmp_path/'archive.fits'
    Response.gaussian(x, .2*SIGMA2FWHM).save(calibration)
    monkeypatch.setattr(archive, '_calibration_path', lambda name: calibration)
    op = Response.from_instrument('test-calibration', x)
    model = G(2.,.1,.7)|op
    recipe_file=tmp_path/'recipe.fits';model.save(recipe_file)
    assert not list(tmp_path.glob('recipe_operator*.fits'))
    np.testing.assert_array_equal(load_model(recipe_file)(x),model(x))
    snapshot=tmp_path/'snapshot.fits';model.save(snapshot,operator_file='calibration.fits')
    Response.gaussian(x, .4*SIGMA2FWHM).save(calibration, overwrite=True)
    with pytest.raises(ValueError,match='calibration or response configuration differs'):load_model(recipe_file)
    np.testing.assert_array_equal(load_model(snapshot)(x),model(x))


def test_gzip_session_and_operator_roundtrip(tmp_path):
    x=np.linspace(-2,2,21)
    op=Response(np.eye(len(x)),x)
    op.save(tmp_path/'operator.fits.gz')
    assert (tmp_path/'operator.fits.gz').read_bytes()[:2] == b'\x1f\x8b'
    np.testing.assert_array_equal(Response.from_fits(tmp_path/'operator.fits.gz').matrix.toarray(),op.matrix.toarray())
    model=G()|op
    model.save(tmp_path/'fit.fits.gz')
    assert (tmp_path/'fit.fits.gz').read_bytes()[:2] == b'\x1f\x8b'
    np.testing.assert_array_equal(load_model(tmp_path/'fit.fits.gz')(x),model(x))


def test_legacy_operator_files_load_as_responses(tmp_path):
    # Files written before Response stored the former class and options in STATE.
    import json
    x = np.linspace(-2, 2, 21)
    path = tmp_path/'legacy.fits'
    Response(np.eye(len(x)), x).save(path)
    with fits.open(path) as hdus:
        hdus = fits.HDUList([hdu.copy() for hdu in hdus])
    hdus[0].header['STATE'] = json.dumps(dict(kind='spectral', name='rsp', flexible=True, z=0., renormalize=False))
    hdus['X'].header['BUNIT'] = 'Angstrom'
    hdus.writeto(path, overwrite=True, checksum=True)
    loaded = Response.from_fits(path)
    np.testing.assert_array_equal(loaded.x, x)
    np.testing.assert_array_equal(loaded.matrix.toarray(), np.eye(len(x)))


def test_packaged_instrument_calibration_with_redshift():
    redshift = .05
    observed = 4750. + 1.25*np.arange(80, 900)
    rest = observed/(1 + redshift)
    rsp = Response.from_instrument('MUSE-WFM', rest, redshift=redshift)
    assert rsp.recipe == {'type': 'instrument', 'instrument': 'MUSE-WFM', 'redshift': redshift}
    assert rsp.x[0] <= rest[0] and rsp.x[-1] >= rest[-1]
    # Requested rest-frame points lie within half a (rest-frame) step of the calibration grid.
    nearest = rsp.x[np.abs(rsp.x[:, None] - rest).argmin(axis=0)]
    assert np.all(np.abs(nearest - rest) <= .5*1.25/(1 + redshift))
    flat = rsp(np.ones(rsp.x.size))
    inner = (rsp.xout > rest[0] + 20) & (rsp.xout < rest[-1] - 20)
    np.testing.assert_allclose(flat[inner], 1., atol=1e-4)   # stored calibration rows sum to 1 within 1e-4
