"""Portable batch results: one expression, parameter maps and compact diagnostics."""
import json
import numpy as np
from astropy.io import fits


def _save_batch(result, filename, wcs=None, overwrite=False, parfilter=None,
                std=True, model=True, cd_matrix=False, operator_file=None,
                covariance=False, **custom_exts):
    from ...io import _primary_hdu, _model_hdu, _operator_files, _serialize_model, _write_session
    from ...parameters import _Expression
    names=list(result.param_names) if parfilter is None else list(parfilter)
    if len(set(names)) != len(names) or not set(names).issubset(result.param_names):
        raise ValueError('parfilter must contain unique parameter names from this result.')
    complete=model and names==list(result.param_names)
    if not complete:
        import warnings
        warnings.warn('Maps-only export: MultiFitResult.load requires the complete model and all parameter maps.',UserWarning)
    if model and result._template_model is None:
        raise ValueError('Saving a model requires a template model.')
    if model:
        for name in result.param_names:
            tied=getattr(result._template_model,name).tied
            if tied and not isinstance(tied,_Expression):
                raise ValueError('Use declarative links to persist a batch model; Python callable links are not saved.')
    if wcs is None:
        wcs = getattr(result, 'wcs', None)
    hdus=[_primary_hdu()]
    hdus[0].header['FORMAT'] = 'PRISMBATCH'
    hdus[0].header['VERSION'] = 1
    if wcs is not None:
        header=wcs.to_header()
        if cd_matrix:
            from ....data.cube import wcs_to_cd_matrix
            wcs_to_cd_matrix(header)
        hdus[0].header.update(header)
    manifest=dict(version=1,shape=list(result.shape),axis=int(result.axis),
                  complete=bool(complete),param_names=list(result.param_names),parameters=[],
                  fit_indices=None if result._fit_indices is None else result._fit_indices.tolist(),
                  fit_info={key:(value.item() if isinstance(value,np.generic) else value)
                            for key,value in result.fit_info.items() if value is None or isinstance(value,(str,bool,int,float,np.generic))},
                  meta=getattr(result,'meta',{}),statistics={},bounds={},covariance=None,
                  x=None,model=None)
    used={'PRIMARY','BATCH_INFO','MODEL_DEF'}
    def array(name,values,unit=None,spatial=False):
        label = name.upper()
        suffix = 1
        while label in used:
            label = f'{name.upper()}_{suffix}'
            suffix += 1
        used.add(label)
        values=np.asarray(values)
        if values.dtype.kind == 'b':
            values = values.astype(np.uint8)
        header=fits.Header()
        if unit is not None:
            header['BUNIT'] = str(unit)
        if spatial and wcs is not None and values.ndim == wcs.celestial.pixel_n_dim:
            header.update(wcs.celestial.to_header())
        hdus.append(fits.ImageHDU(values,header=header,name=label))
        return len(hdus)-1
    if result._x is not None:
        manifest['x'] = array('X', result._x)
    for name in names:
        state=dict(name=name,value=array(name,result._param_array(name),result.get_unit(name),True),std=None)
        if std:
            state['std'] = array(name+'_ERR', result._std_array(name), result.get_unit(name), True)
        manifest['parameters'].append(state)
        bounds=result._metadata_value(name,'bounds',default=(None,None))
        if isinstance(bounds,np.ndarray):
            bounds=tuple(np.asarray([pair[i] for pair in bounds.flat],dtype=float).reshape(result.shape) for i in range(2))
        manifest['bounds'][name]=[dict(hdu=array(f'BOUND_{len(manifest["bounds"])}_{i}',value,spatial=True))
                                if isinstance(value,np.ndarray) else dict(value=None if value is None else float(value))
                                for i,value in enumerate(bounds)]
    for name,values in result._stats.items():
        manifest['statistics'][name]=array('FIT_'+name,values.reshape(result.shape),spatial=True)
    manifest['success']=array('FIT_SUCCESS',result.success,spatial=True)
    manifest['nfev']=array('FIT_NFEV',result.nfev,spatial=True)
    messages,codes=np.unique(np.asarray(result._messages,dtype=str),return_inverse=True)
    manifest['messages']=messages.tolist()
    manifest['message_codes']=array('FIT_MESSAGES',codes.reshape(result.shape),spatial=True)
    if covariance and result.has_cov:
        free=result._fit_indices
        if free is None:
            free = np.arange(len(result.param_names))
        block=result._cov if np.array_equal(free,np.arange(len(result.param_names))) else result._cov[:,free[:,None],free]
        manifest['covariance']=array('PARAM_COV',block.reshape(result.shape+(len(free),len(free))))
        manifest['fit_indices']=free.tolist()
    if result._restart_history is not None:
        manifest['restarts'] = {
            name: dict(hdu=array('RESTART_'+name, values.reshape(result.shape+(values.shape[-1],))),
                       boolean=values.dtype.kind == 'b')
            for name, values in result._restart_history.items()
        }
    if result._deltas is not None:
        manifest['deltas'] = array('DELTA', result.deltas)
    for name,value in custom_exts.items():array(name,value)
    resources=_operator_files(result._template_model,filename,operator_file) if model else {}
    if model:
        definition=_serialize_model(result._template_model,resources)
        hdus.append(_model_hdu(definition));manifest['model']=len(hdus)-1
    document=json.dumps(manifest,default=lambda value:value.item())
    hdus.append(fits.BinTableHDU.from_columns([fits.Column(name='JSON',format=f'{len(document.encode("utf-8"))}A',array=[document])],name='BATCH_INFO'))
    _write_session(hdus,filename,resources,overwrite)


def _load_batch(filename,components=None):
    from .results import MultiFitResult,_MULTIFIT_STAT_KEYS
    from ...io import load_model
    from ..utils import _free_parameter_indices
    from astropy.wcs import WCS
    with fits.open(filename,memmap=True) as hdus:
        if hdus[0].header.get('FORMAT')!='PRISMBATCH' or hdus[0].header.get('VERSION')!=1:
            raise ValueError('Unsupported batch result format or version.')
        for hdu in hdus:
            if hdu.verify_checksum()!=1 or hdu.verify_datasum()!=1:
                raise ValueError('Batch result checksum is missing or invalid.')
        state=json.loads(str(hdus['BATCH_INFO'].data['JSON'][0]))
        if state['version']!=1 or not state['complete']:
            raise ValueError('This is a maps-only export; a complete model and all parameter maps are required.')
        model=load_model(filename,components=components)
        if list(model.param_names)!=state['param_names']:
            raise ValueError('Stored parameter names disagree with the model definition.')
        shape=tuple(state['shape'])
        if not shape or any(not isinstance(size,int) or size<1 for size in shape):
            raise ValueError('Invalid batch spatial shape.')
        if not -len(shape)-1 <= state['axis'] <= len(shape):
            raise ValueError('Invalid stored sample axis.')
        free=_free_parameter_indices(model)
        if state['fit_indices'] is not None and not np.array_equal(free,state['fit_indices']):
            raise ValueError('Stored free-parameter order disagrees with the model.')
        def array(index,expected=None):
            values=np.array(hdus[index].data,copy=True)
            if expected is not None and values.shape!=expected:
                raise ValueError('Stored array shape disagrees with the result dimensions.')
            return values
        x=None if state['x'] is None else array(state['x'])
        if x is not None and x.ndim != 1:
            raise ValueError('Stored spectral grid must be one-dimensional.')
        result=MultiFitResult(shape,model.param_names,model,x=x,axis=state['axis'],fit_indices=free,
                              has_cov=state['covariance'] is not None)
        if [p['name'] for p in state['parameters']] != list(model.param_names):
            raise ValueError('Parameter map inventory disagrees with model.')
        for p in state['parameters']:
            name = p['name']
            result._params[name] = array(p['value'], shape).reshape(-1)
            if p['std'] is not None:
                result._errs[name] = array(p['std'], shape).reshape(-1)
            bounds=tuple(array(v['hdu'],shape) if 'hdu' in v else v['value'] for v in state['bounds'][name])
            result._parameter_metadata[name]=dict(bounds=bounds)
        if set(state['statistics']) != set(_MULTIFIT_STAT_KEYS):
            raise ValueError('Invalid diagnostic inventory.')
        for name, index in state['statistics'].items():
            result._stats[name] = array(index, shape).reshape(-1)
        result._success=array(state['success'],shape).reshape(-1).astype(bool)
        result._nfev=array(state['nfev'],shape).reshape(-1)
        codes=array(state['message_codes'],shape).reshape(-1)
        if codes.dtype.kind not in 'iu' or np.any(codes<0) or np.any(codes>=len(state['messages'])):
            raise ValueError('Invalid diagnostic message codes.')
        result._messages=np.asarray(state['messages'],dtype=object)[codes]
        if result.has_cov:
            block=array(state['covariance'],shape+(len(free),len(free))).reshape(-1,len(free),len(free))
            result._cov[:,free[:,None],free]=block
        if state.get('restarts') is not None:
            result._restart_history = {}
            for name, item in state['restarts'].items():
                values = array(item['hdu'])
                if values.ndim != len(shape)+1 or values.shape[:-1] != shape:
                    raise ValueError('Stored restart history disagrees with the target dimensions.')
                values = values.astype(bool if item['boolean'] else float)
                result._restart_history[name] = values.reshape(result.n_spaxels, values.shape[-1])
        if state.get('deltas') is not None:
            values = array(state['deltas'])
            if values.shape[1:] != shape:
                raise ValueError('Stored deltas disagree with the target dimensions.')
            result._deltas = np.moveaxis(values, 0, -1).reshape(result.n_spaxels, -1)
        result.meta=state.get('meta',{})
        result.fit_info=state['fit_info']
        result.fit_info.update(result=result,nfev=result.nfev,messages=result.messages,param_cov=result.covariance,
                               **{name:result.get_stat(name) for name in _MULTIFIT_STAT_KEYS})
        restarts = result._restart_info()
        if restarts is not None:
            result.fit_info['restarts'] = restarts
        if result._deltas is not None:
            result.fit_info['deltas'] = result.deltas
        header=hdus[0].header.copy()
        header.remove('NAXIS',ignore_missing=True)
        result.wcs=WCS(header) if 'CTYPE1' in header else None
    return result
