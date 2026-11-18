"""Round-trip numerical batch state, including response resources and empirical bases."""
import shutil
import numpy as np
import pytest
from numpy.testing import assert_allclose,assert_array_equal
from astropy.io import fits
from astropy.wcs import WCS
from astropy.modeling.models import Linear1D
from astropy import units as u
from scipy.sparse import diags
from prism.modeling import Model,Component
from prism.modeling.models import BSpline,FixedTemplate
from prism.modeling.lines import GaussianLines
from prism.modeling.fitting import TRF,MultiFitResult
from prism.modeling.io import load_params,load_model
from prism.modeling.operators import LinearOperatorModel


def fitted():
 x=np.linspace(-1,1,31)
 model=Model.from_astropy(Linear1D(.1,1.))
 data=np.array([1+.3*x,2+.6*x,np.full_like(x,np.nan)]).reshape(1,3,-1)
 mask=np.isfinite(data)
 return TRF().multifit(model,x,data,yerr=np.full_like(data,.1),mask=mask,
        bounds={'intercept':(np.zeros((1,3)),np.array([[3.,4.,5.]]))},progress=False)


def test_roundtrip_diagnostics_maps_grid_covariance_bounds_wcs(tmp_path):
 result=fitted();result.meta={'unit':'Jy','zunit':'Angstrom'}
 wcs=WCS(naxis=3);wcs.wcs.ctype=['RA---TAN','DEC--TAN','WAVE'];wcs.wcs.cdelt=[-.001,.001,1e-10]
 filename=tmp_path/'fit.fits';result.save(filename,wcs=wcs,covariance=True)
 restored=MultiFitResult.load(filename)
 assert restored.shape==result.shape and restored.axis==result.axis
 assert restored.param_names==result.param_names
 assert_array_equal(restored._x,result._x)
 assert_allclose(restored.parameters,result.parameters,equal_nan=True)
 assert_allclose(restored.stds,result.stds,equal_nan=True)
 assert_allclose(restored.covariance,result.covariance,equal_nan=True)
 assert_array_equal(restored.success,result.success)
 assert_array_equal(restored.messages,result.messages)
 for key in result.statistics:assert_allclose(restored.statistics[key],result.statistics[key],equal_nan=True)
 assert restored.meta==result.meta
 assert restored.wcs.wcs.ctype[2]=='WAVE'
 assert_allclose(restored(),result(),equal_nan=True)
 assert_allclose(restored[0,1].model.intercept.bounds,(0.,4.))
 assert restored.fit_info['result'] is restored
 assert_allclose(restored.fit_info['stat'],result.fit_info['stat'],equal_nan=True)
 assert set(load_params(filename))==set(result.param_names)
 with pytest.raises(FileExistsError):result.save(filename)
 # Covariance is deliberately optional, not reconstructed from marginal std.
 result.save(filename,overwrite=True,covariance=False,std=False)
 restored=MultiFitResult.load(filename)
 assert restored.covariance is None
 assert np.isnan(restored.stds).all()


def empirical():
 x=np.linspace(4800,6800,151)
 knots=np.r_[[x[0]]*3,np.linspace(x[0],x[-1],5),[x[-1]]*3]
 spline=BSpline(knots,3,name='spline');add=BSpline(knots,3,name='aspline')
 template=FixedTemplate(x,1+.2*np.sin(x/30),name='template')
 source=Model.from_astropy(spline*template+add)
 line=GaussianLines(dict(name=['A','B'],position=[5000,6500]*u.AA),flux=10,fwhm=220,name='lines',redshift=.01)
 line.flux_b.link=.3*line.flux_a
 matrix=diags([.2,.6,.2],[-1,0,1],shape=(len(x),len(x)),format='csr')
 model=source+(line|LinearOperatorModel(matrix,x=x,name='lsf'))
 result=MultiFitResult((2,2),model.param_names,model,x=x,axis=0)
 for name in model.param_names:result._params[name][:]=getattr(model,name).value*(1+np.arange(4)*.02)
 result._success[:]=True;result._messages[:]='Converged — Δχ² stable'
 return result


def test_empirical_template_splines_links_operator_saved_once_and_portable(tmp_path):
 result=empirical();path=tmp_path/'model.fits';result.save(path)
 resources=list(tmp_path.glob('*operator*.fits'));assert len(resources)==1
 folder=tmp_path/'moved';folder.mkdir()
 shutil.copy2(path,folder/path.name)
 for resource in resources:shutil.copy2(resource,folder/resource.name)
 restored=MultiFitResult.load(folder/path.name)
 x=np.linspace(4810,6790,177)
 assert_allclose(restored(x),result(x),rtol=1e-13,atol=1e-13)
 assert_allclose(restored.addcomps['spline*template'](x),result.addcomps['spline*template'](x))
 assert_allclose(restored.comps['spline'](x),result.comps['spline'](x))
 assert restored.get_model(0).components['lines'].flux_b.link is not None
 assert_array_equal(restored.messages,result.messages)
 with fits.open(path) as hdus:assert [h.name for h in hdus].count('MODEL_DEF')==1


def profile(x,flux_identifier_really_long_one,flux_identifier_really_long_two):
 return flux_identifier_really_long_one+flux_identifier_really_long_two*x


def test_full_parameter_names_and_explicit_custom_definitions(tmp_path):
 model=Component(profile,dict(flux_identifier_really_long_one=1.,flux_identifier_really_long_two=.1),name='trend')
 result=MultiFitResult((2,),model.param_names,model,x=np.arange(4.))
 for name in model.param_names:result._params[name][:]=getattr(model,name).value
 path=tmp_path/'model.fits';result.save(path)
 assert set(load_params(path))==set(model.param_names)
 restored=MultiFitResult.load(path,components={'trend':model})
 assert_allclose(restored(),result())


def test_partial_exports_and_corrupt_files_fail_explicitly(tmp_path):
 result=fitted();path=tmp_path/'maps.fits'
 with pytest.warns(UserWarning,match='Maps-only'):result.save(path,model=False)
 with pytest.raises(ValueError,match='maps-only'):MultiFitResult.load(path)
 with pytest.warns(UserWarning,match='Maps-only'):result.save(path,parfilter=[result.param_names[0]],overwrite=True)
 assert list(load_params(path))==[result.param_names[0]]
 result.save(path,overwrite=True)
 with fits.open(path) as hdus:offset=hdus[1].fileinfo()['datLoc']
 with open(path,'r+b') as stream:
  stream.seek(offset+7);value=stream.read(1);stream.seek(offset+7);stream.write(bytes([value[0]^1]))
 with pytest.raises(ValueError,match='checksum'):MultiFitResult.load(path)


def trend(x,intercept,slope):return intercept+slope*x


def test_free_covariance_block_with_links_and_nonfinite_models(tmp_path):
 model=Component(trend,{'intercept':1.,'slope':.1},name='trend')
 model.slope.link=.2*model.intercept
 x=np.linspace(-1,1,31)
 result=TRF().multifit(model,x,np.array([2*(1+.2*x),3*(1+.2*x)]),yerr=np.full((2,len(x)),.1),progress=False)
 path=tmp_path/'linked.fits';result.save(path,covariance=True)
 restored=MultiFitResult.load(path,components={'trend':model})
 assert_allclose(restored.covariance,result.covariance,equal_nan=True)
 assert_array_equal(restored._fit_indices,result._fit_indices)
 assert_allclose(restored(),result())
 with fits.open(path) as hdus:assert hdus['PARAM_COV'].data.shape==(2,1,1)
