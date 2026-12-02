"""Restart contracts against known solutions, controlled failures, and processes."""
import numpy as np
import pytest
from astropy.modeling import models
from numpy.testing import assert_allclose, assert_array_equal

from prism.modeling import Component
from prism.modeling.fitting import (
    Dataset, FitResult, MultiFitResult, TRF, SherpaLM, HAS_SHERPA,
    FittingWithRestarts, FittingWithOutlierRemoval,
)
from prism.modeling.models import BSpline


class Controlled(TRF):
    """Expose starts and overwrite covariance to check winner ownership."""
    def __init__(self, outcomes):
        super().__init__()
        self.outcomes = outcomes
        self.starts = []
        self.shared_covariance = None

    def _fit_problem(self, problem, **kwargs):
        self.starts.append(problem.parameters.values.copy())
        outcome = self.outcomes[(len(self.starts)-1) % len(self.outcomes)]
        if isinstance(outcome, Exception):
            raise outcome
        value, cost, success = outcome
        values = problem.parameters.values.copy()
        values[0] = value
        if self.shared_covariance is None:
            self.shared_covariance = np.eye(len(values))
        self.shared_covariance[:] = np.eye(len(values)) * (len(self.starts)+1)
        self.fit_info = dict(
            success=success, cost=cost, stat=2*cost, nfev=3,
            ndata=problem.ndata, nfree=len(values),
            dof=problem.ndata-len(values), message='controlled',
            param_cov=self.shared_covariance,
        )
        return problem.finish(values)


def linear_data():
    x = np.linspace(-2, 2, 61)
    error = np.full_like(x, .1)
    return x, 2*x+1+.01*np.sin(x), error


@pytest.mark.parametrize('engine', [
    TRF, pytest.param(SherpaLM, marks=pytest.mark.skipif(not HAS_SHERPA, reason='Sherpa unavailable')),
])
def test_zero_restarts_matches_backend_and_preserves_input(engine):
    x,y,e = linear_data()
    model = models.Linear1D(.3,.2)
    initial = model.parameters.copy()
    expected = engine()(model,x,y,yerr=e)
    actual = FittingWithRestarts(engine(),perturb={},nrestart=0)(model,x,y,yerr=e)
    assert_allclose(actual.parameters,expected.parameters,rtol=1e-8)
    assert_allclose(actual.covariance,expected.covariance,rtol=1e-7)
    assert actual.fit_info['nfev'] == expected.fit_info['nfev']
    assert 'restarts' not in actual.fit_info
    assert_array_equal(model.parameters,initial)


def test_winner_parameters_covariance_diagnostics_and_total_work():
    x,y,e = linear_data()
    backend = Controlled([(1,10,True),(2,1,True),(3,.1,False)])
    fitter = FittingWithRestarts(backend,perturb={'slope':1},nrestart=2,seed=7,history=True)
    result = fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert result.params['slope'].value == 2
    assert_allclose(result.covariance,np.eye(2)*3)
    assert_allclose(fitter.covariance,result.covariance)
    assert result.fit_info['cost'] == 1
    assert result.fit_info['success']
    assert result.fit_info['nfev'] == 9
    history = result.fit_info['restarts']
    assert_array_equal(history['selected'],[True,True,False])
    assert_array_equal(history['cost'],[10,1,.1])
    assert history['improvement'][1] == 9


@pytest.mark.parametrize('center,expected', [('initial',[.2,.2]),('best',[2,3])])
def test_custom_reference_and_omitted_parameters(center,expected):
    x,y,e = linear_data()
    centers = []
    def starts(reference,rng):
        centers.append(reference['slope'])
        with pytest.raises(TypeError):
            reference['slope'] = 100
        return {'slope':reference['slope']}
    backend = Controlled([(2,3,True),(3,2,True),(4,1,True)])
    fitter = FittingWithRestarts(backend,perturb=starts,nrestart=2,center=center)
    fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert_allclose(centers,expected)
    assert_allclose(np.array(backend.starts)[:,1],.1)


def test_best_reference_waits_for_convergence_and_reports_incomplete_fit():
    x,y,e = linear_data()
    references=[]
    def starts(center,rng):
        references.append(center['slope'])
        return {}
    fitter=FittingWithRestarts(
        Controlled([(1,3,False),(2,2,False),(3,1,False)]),
        perturb=starts,nrestart=2,center='best',
    )
    result=fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert_allclose(references,[.2,.2])
    assert result.params['slope'].value == 3
    assert not result.fit_info['success']


def test_uniform_intersection_avoids_boundary_pileup():
    x,y,e=linear_data()
    backend=Controlled([(.2,1,True)])
    model=models.Linear1D(.2,.1,bounds={'slope':(0,1)})
    fitter=FittingWithRestarts(backend,perturb={'slope':10},nrestart=400,seed=42)
    fitter(model,x,y,yerr=e)
    samples=np.array(backend.starts)[1:,0]
    assert np.all((samples>0)&(samples<1))
    assert abs(np.mean(samples)-.5)<.05


def trend(x,a,b):
    return a+b*x


def derivative(x,a,b):
    return np.array([np.ones_like(x),x])


def test_fixed_links_and_effective_linked_bounds():
    x,y,e=linear_data()
    model=Component(trend,dict(a=.2,b=1.4),derivative=derivative,name='trend')
    model.b.link=1+2*model.a
    model.b.bounds=(1,3)
    name=next(name for name in model.param_names if name.startswith('a'))
    fitter=FittingWithRestarts(TRF(),perturb={name:10},seed=4,history=True)
    result=fitter(model,x,trend(x,.7,2.4),yerr=e)
    assert result.fit_info['nfree']==1
    assert result.model.a.value == pytest.approx(.7)
    assert result.model.b.value == pytest.approx(2.4)
    with pytest.raises(ValueError,match='must be free'):
        FittingWithRestarts(TRF(),perturb={model.param_names[1]:1})(model,x,y,yerr=e)


@pytest.mark.parametrize('perturb,exception', [
    ({'missing':1},KeyError),({'slope':-1},ValueError),({'slope':np.inf},ValueError),
    (lambda c,r: [],TypeError),(lambda c,r: {'missing':1},ValueError),
    (lambda c,r: {'slope':np.nan},ValueError),(lambda c,r: {'slope':100},ValueError),
])
def test_invalid_perturbations_are_explicit(perturb,exception):
    x,y,e=linear_data()
    model=models.Linear1D(.2,.1,bounds={'slope':(0,5)})
    with pytest.raises(exception):
        FittingWithRestarts(TRF(),perturb=perturb,nrestart=1)(model,x,y,yerr=e)


def test_numerical_failure_can_recover_and_all_failed_attempts_raise():
    x,y,e=linear_data()
    fitter=FittingWithRestarts(
        Controlled([ValueError('numerical failure'),(2,1,True)]),
        perturb={'slope':1},nrestart=1,history=True,
    )
    result=fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert result.fit_info['success']
    assert result.fit_info['nfev'] is None
    assert np.isnan(result.fit_info['restarts']['cost'][0])
    fitter=FittingWithRestarts(Controlled([ValueError('numerical failure')]),perturb={},nrestart=1)
    with pytest.raises(ValueError,match='numerical failure'):
        fitter(models.Linear1D(.2,.1),x,y,yerr=e)


def test_duplicate_start_ties_keep_first_covariance():
    x,y,e=linear_data()
    fitter=FittingWithRestarts(Controlled([(1,2,True),(2,2,True)]),perturb={},nrestart=1)
    result=fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert result.params['slope'].value==1
    assert_allclose(result.covariance,2*np.eye(2))


@pytest.mark.parametrize('history',[False,True])
def test_multifit_serial_parallel_and_optional_persistence(history,tmp_path):
    x=np.linspace(0,1,51)
    model=BSpline([0,0,1,1],degree=1)
    values=np.stack([2+3*x+.01*np.sin(5*x),1-2*x,3+x,2+x]).reshape(2,2,len(x))
    mask=np.ones_like(values,dtype=bool)
    mask[1,1]=False
    kwargs=dict(yerr=np.full_like(values,.1),mask=mask,axis=-1,progress=False)
    options=dict(perturb={name:2 for name in model.param_names},seed=42,history=history,nrestart=2)
    serial=FittingWithRestarts(TRF(),**options).multifit(model,x,values,nproc=1,**kwargs)
    parallel=FittingWithRestarts(TRF(),**options).multifit(model,x,values,nproc=2,**kwargs)
    assert_array_equal(serial.success,parallel.success)
    assert_array_equal(serial.success,[[True,True],[True,False]])
    for name in model.param_names:
        assert_allclose(serial.params[name].value,parallel.params[name].value,equal_nan=True,atol=1e-10)
    if history:
        for name,a in serial.fit_info['restarts'].items():
            assert a.shape==(2,2,3)
            assert_allclose(a,parallel.fit_info['restarts'][name],equal_nan=True,atol=1e-10)
        assert not serial.fit_info['restarts']['cost'].flags.writeable
        assert serial[0,0].fit_info['restarts']['cost'].shape==(3,)
    else:
        assert 'restarts' not in serial.fit_info
        assert serial._restart_history is None
    path=tmp_path/'batch.fits'
    serial.save(path)
    restored=MultiFitResult.load(path)
    assert_array_equal(restored.success,serial.success)
    if history:
        for name,a in serial.fit_info['restarts'].items():
            assert_allclose(restored.fit_info['restarts'][name],a,equal_nan=True)
    else:
        assert 'restarts' not in restored.fit_info


def test_named_streams_are_order_and_process_independent():
    x,y,e=linear_data()
    data={name:Dataset(x,y,yerr=e) for name in ('alpha','beta')}
    model=models.Linear1D(.2,.1)
    options=dict(perturb={'slope':2,'intercept':2},seed=13,nrestart=3,history=True)
    serial=FittingWithRestarts(TRF(),**options).multifit(model,data,nproc=1,progress=False)
    parallel=FittingWithRestarts(TRF(),**options).multifit(
        model,dict(reversed(list(data.items()))),nproc=2,progress=False)
    for label in data:
        assert_allclose(serial[label].parameters,parallel[label].parameters,atol=1e-10)
        for name,a in serial[label].fit_info['restarts'].items():
            assert_allclose(a,parallel[label].fit_info['restarts'][name],equal_nan=True,atol=1e-10)


def test_history_single_roundtrip_and_inplace(tmp_path):
    x=np.linspace(0,1,51)
    model=BSpline([0,0,1,1],degree=1)
    fitter=FittingWithRestarts(TRF(),perturb={name:2 for name in model.param_names},seed=5,history=True)
    result=fitter(model,x,1+2*x,yerr=np.full_like(x,.1),inplace=True)
    assert_allclose(model.parameters,result.parameters)
    path=tmp_path/'single.fits'
    result.save(path)
    restored=FitResult.load(path)
    for name,a in result.fit_info['restarts'].items():
        assert_allclose(restored.fit_info['restarts'][name],a,equal_nan=True)
    assert_allclose(restored.covariance,result.covariance)


def test_outlier_removal_around_restarts_retains_fixed_mask_comparisons():
    x,y,e=linear_data()
    y[13]+=10
    baseline=FittingWithOutlierRemoval(TRF(),niter=3)(models.Linear1D(.2,.1),x,y,yerr=e)
    fitter=FittingWithOutlierRemoval(
        FittingWithRestarts(TRF(),perturb={'slope':2},seed=3,history=True),niter=3,
    )
    actual=fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert_array_equal(actual.dataset.mask,baseline.dataset.mask)
    assert not actual.dataset.mask[13]
    assert_allclose(actual.parameters,baseline.parameters,atol=1e-8)
    assert len(actual.fit_info['restarts']['cost'])==5


def test_jointfit_uses_the_same_prepared_restart_path():
    x=np.linspace(0,1,51)
    model=BSpline([0,0,1,1],degree=1)
    data={name:(model,Dataset(x,1+2*x,yerr=np.full_like(x,.1))) for name in ('blue','red')}
    one=TRF().jointfit(data)
    options={name:2 for name,p in one.params.items() if not p.fixed and not p.tied}
    actual=FittingWithRestarts(TRF(),perturb=options,seed=3).jointfit(data)
    assert_allclose(actual.parameters,one.parameters,atol=1e-8)
    assert_allclose(actual.covariance,one.covariance,rtol=1e-7)


def test_restarts_escape_a_known_local_minimum():
    rng=np.random.default_rng(42)
    x=np.linspace(-7,7,401)
    truth=models.Gaussian1D(2,-3,.4)+models.Gaussian1D(1.2,3,.5)
    error=np.full_like(x,.04)
    y=truth(x)+rng.normal(0,error)
    bounds={'amplitude':(0,5),'mean':(-6,6),'stddev':(.15,1.5)}
    initial=models.Gaussian1D(1.7,-3,.6,bounds=bounds)+models.Gaussian1D(.7,-2.5,.5,bounds=bounds)
    base=TRF(x_scale='jac')(initial,x,y,yerr=error)
    def starts(center,rng):
        return {'mean_0':rng.uniform(-6,6),'mean_1':rng.uniform(-6,6)}
    result=FittingWithRestarts(TRF(x_scale='jac'),perturb=starts,nrestart=8,seed=42,history=True)(
        initial,x,y,yerr=error)
    assert result.fit_info['success']
    assert result.fit_info['stat']<500
    assert base.fit_info['stat']>10000
    assert_allclose(np.sort([result.model.mean_0.value,result.model.mean_1.value]),[-3,3],atol=.03)


@pytest.mark.parametrize('nproc',[1,2])
def test_history_survives_all_failed_batch_attempts(nproc):
    x,y,e=linear_data()
    fitter=FittingWithRestarts(
        Controlled([ValueError('numerical failure')]),perturb={'slope':1},
        nrestart=2,seed=3,history=True,
    )
    result=fitter.multifit(models.Linear1D(.2,.1),x,np.stack([y,y]),
                          nproc=nproc,progress=False)
    assert not np.any(result.success)
    assert 'restarts' in result.fit_info
    assert result.fit_info['restarts']['cost'].shape==(2,3)
    assert np.all(np.isnan(result.fit_info['restarts']['cost']))
    assert np.all(np.isnan(result.nfev))
    assert all('numerical failure' in message for message in result.messages)


def test_nested_multifit_validates_perturbations_before_fitting():
    x,y,e=linear_data()
    fitter=FittingWithOutlierRemoval(FittingWithRestarts(TRF(),perturb={'missing':1}))
    with pytest.raises(KeyError,match='Unknown perturbation'):
        fitter.multifit(models.Linear1D(.2,.1),x,np.stack([y,y]),progress=False)


def test_evaluation_budget_applies_to_each_attempt():
    x,y,e=linear_data()
    fitter=FittingWithRestarts(TRF(),perturb={'slope':1},nrestart=2,history=True)
    fitter.max_evaluations=1
    result=fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert not result.fit_info['success']
    assert result.fit_info['nfev']==3
    assert_array_equal(result.fit_info['restarts']['nfev'],[1,1,1])


def test_robust_loss_selects_cost_and_preserves_reported_statistic():
    class Robust(Controlled):
        def _fit_problem(self,problem,**kwargs):
            result=super()._fit_problem(problem,**kwargs)
            self.fit_info['stat']=1000 if len(self.starts)==1 else 1
            return result
    x,y,e=linear_data()
    fitter=FittingWithRestarts(Robust([(1,1,True),(2,10,True)]),perturb={},nrestart=1)
    result=fitter(models.Linear1D(.2,.1),x,y,yerr=e)
    assert result.params['slope'].value==1
    assert result.fit_info['cost']==1
    assert result.fit_info['stat']==1000


def test_mapped_bounds_and_bin_history_use_local_starts():
    x,y,e=linear_data()
    values=np.stack([y,y,3*x+1])
    fitter=FittingWithRestarts(TRF(),perturb={'slope':20},nrestart=2,history=True,seed=9)
    result=fitter.multifit(
        models.Linear1D(.2,.1),x,values,yerr=np.full_like(values,.1),
        initpars={'slope':np.array([.5,.5,2.5])},
        bounds={'slope':(np.array([0,0,2]),np.array([2.5,2.5,4]))},
        binmap=np.array([3,3,7]),axis=1,progress=False,
    )
    assert np.all(result.success)
    expected = [np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), row, rcond=None)[0][0]
                for row in values]
    assert_allclose(result.slope.value, expected, atol=1e-8)
    assert_array_equal(result.fit_info['restarts']['cost'][0],result.fit_info['restarts']['cost'][1])


@pytest.mark.parametrize('setting,value,exception',[
    ('nrestart',-1,ValueError),('nrestart',True,ValueError),('nrestart',1.5,ValueError),
    ('center','last',ValueError),('seed',-1,ValueError),('seed',True,ValueError),
    ('perturb',None,TypeError),
])
def test_constructor_contracts(setting,value,exception):
    options=dict(perturb={'slope':1})
    options[setting]=value
    with pytest.raises(exception):
        FittingWithRestarts(TRF(),**options)


@pytest.mark.parametrize('custom',[False,True])
def test_vector_parameters_retain_shapes_and_covariance_order(custom):
    from test_fit_parameters import VectorModel
    x=np.linspace(-1,1,51)
    model=VectorModel(bias=2,fixed={'bias':True})
    if custom:
        def perturb(center,rng):
            assert center['coefficients'].shape==(2,)
            assert not center['coefficients'].flags.writeable
            return {'coefficients':center['coefficients']+rng.uniform(-.5,.5,size=2)}
    else:
        perturb={'coefficients':np.array([1.,2.])}
    result=FittingWithRestarts(TRF(),perturb=perturb,seed=7)(
        model,x,5+4*x,yerr=np.full_like(x,.1))
    assert_allclose(result.parameters,[3,4,2],atol=1e-7)
    assert result.covariance.shape==(2,2)
    assert_array_equal(result.fit_indices,[0,1])


@pytest.mark.parametrize('nproc',[1,2])
def test_named_source_response_links_survive_each_restart(nproc):
    from test_multifit_datasets import Gain, source
    from scipy.sparse import eye
    x=np.linspace(-2,2,61)
    response=Gain(matrix=eye(len(x)),x=x)
    model=source()
    model.slope.link=response.gain
    data={
        label:Dataset(x,gain*(intercept+gain*x),yerr=np.full_like(x,.1),response=response)
        for label,gain,intercept in [('alpha',.8,2.),('beta',1.3,3.)]
    }
    perturb={'intercept_0': 1.0}  # Full name after composing source and response.
    fitted=FittingWithRestarts(TRF(),perturb=perturb,seed=9,history=True).multifit(
        model,data,nproc=nproc,progress=False)
    for label,gain,intercept in [('alpha',.8,2.),('beta',1.3,3.)]:
        result=fitted[label]
        assert result.fit_info['success']
        assert result.dataset.response.gain.value==pytest.approx(gain,abs=1e-6)
        assert result.model.intercept.value==pytest.approx(intercept,abs=1e-6)
        assert result.model.slope.value==pytest.approx(gain,abs=1e-6)
        assert_allclose(result.predict(),data[label].y,atol=1e-6)
    assert response.gain.value==.7
    assert model.intercept.value==.4
