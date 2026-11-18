"""Prepared batch predictions: independent folding reference, buffers and state isolation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import diags
from astropy.modeling.models import Linear1D
from astropy.modeling import Parameter
from prism.modeling import Model,Component
from prism.modeling.lines import GaussianLines
from astropy import units as u
from prism.modeling.operators import LinearOperatorModel
from prism.modeling.fitting import MultiFitResult


def make_result(model,x,axis=0):
    result=MultiFitResult((2,3),model.param_names,model,x=x,axis=axis)
    for i,name in enumerate(model.param_names):
        result._params[name][:]=getattr(model,name).value*(1+np.arange(6)*.03)
    return result


def reference(result,x,axis=0,component=None,additive=False):
    from prism.modeling.models import get_components
    out=np.full(result.shape+(len(x),),np.nan)
    for index in np.ndindex(result.shape):
        if not np.isfinite(result._parameter_vector(np.ravel_multi_index(index,result.shape))).all():continue
        model=result.get_model(index)
        if component is not None:model=get_components(model,additive=additive)[component]
        out[index]=model(x)
    return np.moveaxis(out,-1,axis)


def test_native_fold_interpolation_links_and_missing_targets_against_independent_formula():
    from prism.modeling.lines.profiles import C_KMS,SIGMA2FWHM
    x=np.linspace(4970.,5030.,121)
    matrix=diags([.2,.6,.2],[-1,0,1],shape=(len(x),len(x)),format='csr')
    line=GaussianLines(dict(name=['A'],position=[5000.]*u.AA),flux=8.,fwhm=200.,name='line')
    continuum=Component(lambda x,c,slope:c+slope*(x-5000),{'c':2.,'slope':.01},name='continuum')
    line.flux_a.link=4*continuum.c
    graph=continuum+(line|LinearOperatorModel(matrix,x=x,name='response'))
    result=make_result(graph,x)
    result._params[result.param_names[0]][-1]=np.nan
    before={name:values.copy() for name,values in result._params.items()}
    template=result._template_model.parameters.copy()
    query=np.linspace(4968.,5032.,153)
    expected=np.full((len(query),2,3),np.nan)
    for index in np.ndindex((2,3)):
        flat=np.ravel_multi_index(index,(2,3))
        if flat==5:continue
        m=result.get_model(index);c=m.components['continuum'];p=m.components['line']
        offset=p.offset.value;z=p.redshift.value
        center=5000*np.exp(offset/C_KMS)*(1+z)
        sigma=center*p.fwhm.value/(C_KMS*SIGMA2FWHM)
        intrinsic=4*c.c.value*np.exp(-.5*((x-center)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
        folded=matrix@intrinsic
        expected[:,index[0],index[1]]=c.c.value+c.slope.value*(query-5000)+np.interp(query,x,folded,left=0,right=0)
    assert_allclose(result(query),expected,rtol=2e-13,atol=2e-13,equal_nan=True)
    assert_allclose(result(query),reference(result,query),rtol=1e-13,equal_nan=True)
    assert_allclose(result.comps['line'](query),reference(result,query,component='line'),rtol=1e-13,equal_nan=True)
    for name in before:assert_array_equal(result._params[name],before[name])
    assert_array_equal(result._template_model.parameters,template)


@pytest.mark.parametrize('native',[True,False])
@pytest.mark.parametrize('axis',[0,1,-1])
def test_buffers_axes_strided_arrays_and_disk_output(native,axis,tmp_path):
    model=Linear1D(.03,2.)
    if native:model=Model.from_astropy(model)
    x=np.linspace(0,1,17);result=make_result(model,x,axis=axis)
    expected=reference(result,x,axis=axis)
    out=np.empty(expected.shape,dtype=np.float32)
    assert result.evaluate(out=out) is out
    assert_allclose(out,expected,rtol=1e-7)
    # A view with every other element tests that output writes cannot reshape-copy.
    backing=np.full(expected.shape[:-1]+(expected.shape[-1]*2,),-99.)
    view=backing[...,::2]
    assert result(x,out=view) is view
    assert_allclose(view,expected)
    assert_array_equal(backing[...,1::2],-99.)
    disk=np.memmap(tmp_path/'model.dat',mode='w+',dtype='float64',shape=expected.shape)
    assert result.evaluate(out=disk) is disk
    disk.flush();assert_allclose(np.memmap(tmp_path/'model.dat',mode='r',dtype='float64',shape=expected.shape),expected)
    result._params[result.param_names[0]][1]=np.nan
    result(out=out)
    assert np.isnan(np.moveaxis(out,axis,-1)[0,1]).all()


def test_component_destinations_and_additive_sum():
    x=np.linspace(1,2,13)
    a=Component(lambda x,a:np.full_like(x,a),{'a':2.},name='a')
    b=Component(lambda x,b:b*x,{'b':.2},name='b')
    result=make_result(a+b,x)
    out=np.empty((len(x),2,3))
    assert result.comps['a'](x,out=out) is out
    expected=reference(result,x,component='a')
    assert_allclose(out,expected)
    assert result.evaluate_component('a',out=out) is out
    assert_allclose(out,expected)
    assert result.evaluate_addcomponent('a',out=out) is out
    assert result.addcomps['a'].evaluate(out=out) is out
    assert_allclose(out+result.addcomps['b'](),result())


def test_output_validation_and_strict_response():
    x=np.arange(5.)
    result=make_result(Model.from_astropy(Linear1D()),x)
    for out in [np.zeros((2,3,5)),np.zeros((5,2,3),dtype=int),np.zeros((5,2,3),dtype=complex)]:
        with pytest.raises(ValueError,match='out'):result(out=out)
    out=np.zeros((5,2,3));out.setflags(write=False)
    with pytest.raises(ValueError,match='writable'):result(out=out)
    with pytest.raises(ValueError,match='axis'):result(axis=3)
    with pytest.raises(ValueError,match='one-dimensional'):result(np.ones((2,3)))
    result._params[result.param_names[0]]=np.zeros(30)
    with pytest.raises(ValueError,match='overlap'):result(out=result._params[result.param_names[0]].reshape(5,2,3))
    strict=make_result(Model.from_astropy(Linear1D())|LinearOperatorModel(diags(np.ones(5)),x=x,flexible=False),x)
    with pytest.raises(ValueError,match='grid'):strict(x+.1)


class Gain(LinearOperatorModel):
    gain=Parameter(default=1.)
    def get_matrix(self,x=None,*parameters):
        return self.matrix*(parameters[0] if parameters else self.gain.value)


def test_parameter_dependent_response_is_not_frozen():
    x=np.linspace(0,2,15)
    source=Model.from_astropy(Linear1D(.4,2.))
    graph=source|Gain(matrix=diags(np.ones(len(x))),x=x,name='gain')
    result=make_result(graph,x)
    result._params['gain_1'][:]=np.arange(6.)+.5
    assert_allclose(result(),reference(result,x))
    assert not np.allclose(result()[:,0,0],result()[:,1,0])
