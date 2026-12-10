"""
YAML serialization hooks for Prism models and explicit composition trees.

Registration supports line models/groups, compound models, generic Astropy
one-dimensional models, fixed linear-operator pipes and native convolution
operators. FITS sessions reference
external sparse operator resources through per-call loader/dumper context;
standalone YAML embeds fixed matrices. Registered instrument recipes rebuild
responses and verify their content fingerprint. Missing resources or unsupported
operator behavior raise errors instead of dropping the operator.

Declarative links are stored by the FITS session writer as an explicit graph.
Callable parameter links are marked but must be restored explicitly by analysis
code. Import ``prism.modeling.models`` to register these hooks.
"""

import warnings
import numpy as np
import astropy.units as u


from astropy.modeling.core import CompoundModel

from astropy.io.misc.yaml import AstropyDumper, AstropyLoader

from .operators.response import _is_response_pipe

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _param_state(param, dumper):
    """Compact serialisable dict for one Astropy Parameter."""
    from .parameters import _Expression
    declarative = isinstance(param.tied, _Expression)
    if declarative and not getattr(dumper, 'declarative_links', False):
        raise ValueError('Save declarative parameter links through model.save(), which records the complete model graph.')
    state = {
        'value':  float(param.value),
        'unit': param.unit.to_string() if param.unit is not None else None,
        'fixed':  bool(param.fixed),
        'tied':   bool(param.tied) and not declarative,
        'bounds': list(param.bounds) if param.bounds != (None, None) else [None, None],
    }
    # Persist prism uncertainty attributes when available; scalars only.
    for attr in ('std', 'lolim', 'uplim', 'median'):
        raw = getattr(param, attr, None)
        if raw is None:
            continue
        try:
            val = float(raw)
            if np.isfinite(val):
                state[attr] = val
        except (TypeError, ValueError):
            pass  # skip array-valued or non-serialisable extras
    return state

def _restore_param(model, name, state):
    param = getattr(model, name)
    if state.get('unit') is not None:
        setattr(model, name, state['value'] * u.Unit(state['unit']))
    else:
        param.value = state['value']
    param.fixed = state['fixed']
    param.bounds = tuple(state['bounds'])
    if state.get('tied', False):
        warnings.warn(
            f"Restore the analysis's callable link for {model.name or type(model).__name__}.{name} "
            "before refitting or covariance propagation; Python links are not serialized.",
            UserWarning, stacklevel=3)
    # Restore prism uncertainty attributes if present.
    for attr in ('std', 'lolim', 'uplim', 'median'):
        if attr in state:
            try:
                setattr(param, attr, float(state[attr]))
            except (TypeError, ValueError):
                pass

# ---------------------------------------------------------------------------
# Generic Astropy Fittable1DModel  (fallback for unregistered models)
# ---------------------------------------------------------------------------

def _astropy_model_representer(dumper, obj):
    """Generic representer for any Astropy Fittable1DModel without a prism hook."""
    cls = type(obj)
    if not cls.__module__.startswith('astropy.modeling.'):
        raise ValueError(f'No reconstruction rule for model class {cls.__module__}.{cls.__qualname__}.')
    state = {
        '_class': f'{cls.__module__}.{cls.__qualname__}',
    }
    if obj.name:
        state['_name'] = obj.name
    for pn in obj.param_names:
        state[pn] = _param_state(getattr(obj, pn), dumper)
    return dumper.represent_mapping('!prism.AstropyModel', state)


def _astropy_model_constructor(loader, node):
    """Reconstruct an Astropy model from its module path + parameter state."""
    import importlib
    mapping = loader.construct_mapping(node, deep=True)
    class_path = mapping.pop('_class')
    mdl_name = mapping.pop('_name', None)

    if not class_path.startswith('astropy.modeling.'):
        raise ValueError(
            f"Cannot deserialize model class '{class_path}': "
            "only astropy.modeling classes are supported."
        )

    module_path, class_name = class_path.rsplit('.', 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    obj = cls(name=mdl_name)
    for pn, state in mapping.items():
        if hasattr(obj, pn):
            _restore_param(obj, pn, state)
    return obj


def _builtin_representer(dumper, obj):
    from .models.empirical import _Template, _Spline, _Library
    from .models.tabulated import _Grid
    state = dict(name=obj.name, parameters={
        name: _param_state(getattr(obj, name), dumper) for name in obj.param_names})
    if isinstance(obj, _Template):
        state.update(kind='template', x=obj._x, y=obj._y,
                     interp_kind=obj._interp_kind, fill_value=obj._fill_value,
                     bounds_error=obj._bounds_error)
    elif isinstance(obj, _Spline):
        state.update(kind='spline', knots=obj._knots, degree=obj._degree)
    elif isinstance(obj, _Library):
        state.update(kind='templates', x=obj._x, templates=obj._templates,
                     interp_kind=obj._interp_kind, fill_value=obj._fill_value)
    elif isinstance(obj, _Grid):
        state.update(kind='tabulated', x=obj._x, spectra=obj._spectra,
                     axes=[[key, axis] for key, axis in zip(obj._names, obj._axes)],
                     log=[key for key, flag in zip(obj._names, obj._log) if flag],
                     norm=obj._norm, transform=obj._transform)
    else:
        state.update(kind='balmer_flambda')
    return dumper.represent_mapping('!prism.NativeBuiltin', state)


def _builtin_constructor(loader, node):
    from .models.empirical import FixedTemplate, Templates, BSpline
    from .models.tabulated import Tabulated
    from .astro.agn import BalmerContinuum
    state = loader.construct_mapping(node, deep=True)
    if state['kind'] == 'template':
        model = FixedTemplate(state['x'], state['y'], interp_kind=state['interp_kind'],
                              fill_value=state['fill_value'], bounds_error=state['bounds_error'],
                              name=state['name'])
    elif state['kind'] == 'spline':
        model = BSpline(state['knots'], degree=state['degree'], name=state['name'])
    elif state['kind'] == 'templates':
        model = Templates(state['x'], state['templates'], interp_kind=state['interp_kind'],
                          fill_value=state['fill_value'], name=state['name'])
    elif state['kind'] == 'tabulated':
        model = Tabulated(state['x'], state['spectra'], dict(state['axes']), log=state['log'],
                          norm=1. if state['norm'] else None, transform=state['transform'],
                          name=state['name'])
    elif state['kind'] == 'balmer_flambda':
        model = BalmerContinuum(name=state['name'])
    else:
        raise ValueError('Unknown native built-in model recipe.')
    if set(model.param_names) != set(state['parameters']):
        raise ValueError('Saved parameters do not match the built-in model setup.')
    for name, value in state['parameters'].items():
        _restore_param(model.component, name, value)
    return model.component


# ---------------------------------------------------------------------------
# Compound models
# ---------------------------------------------------------------------------


def _profile_recipe(profile, derivative):
    """Whitelist built-in numeric profile state; never serialize Python code."""
    from .astro.lines.profiles import (GaussianProfile, LorentzianProfile, VoigtProfile,
                                 _GaussianFluxProfile, _LorentzianFluxProfile, _VoigtFluxProfile)
    if type(profile) not in (GaussianProfile, LorentzianProfile, VoigtProfile,
                             _GaussianFluxProfile, _LorentzianFluxProfile, _VoigtFluxProfile):
        return None
    analytic = derivative is not None
    if analytic and (getattr(derivative, '__self__', None) is not profile
                     or getattr(derivative, '__func__', None) is not type(profile).derivative):
        return None
    return dict(kind=type(profile).__name__, position_unit=profile.position_unit.to_string(),
                instfwhm=np.asarray(profile._instfwhm).tolist(), analytic=analytic)


def _restore_profile(recipe):
    from .astro.lines.profiles import (GaussianProfile, LorentzianProfile, VoigtProfile,
                                 _GaussianFluxProfile, _LorentzianFluxProfile, _VoigtFluxProfile)
    classes = {cls.__name__: cls for cls in (GaussianProfile, LorentzianProfile, VoigtProfile,
                             _GaussianFluxProfile, _LorentzianFluxProfile, _VoigtFluxProfile)}
    if recipe['kind'] not in classes:
        raise ValueError('Unknown saved line-profile recipe.')
    profile = classes[recipe['kind']](instfwhm=recipe['instfwhm'], position_unit=recipe['position_unit'])
    return profile, profile.derivative if recipe['analytic'] else None


def _lineset_representer(dumper, obj):
    if not obj.name:
        raise ValueError('Name custom line components before saving.')
    state = dict(kind=getattr(getattr(obj, '_model_class', None), '__name__', None),
                 name=obj.name, setup=obj._setup, profile=_profile_recipe(obj._profile, obj._derivative), parameters={
        name: _param_state(getattr(obj, name), dumper) for name in obj.param_names})
    return dumper.represent_mapping('!prism.LineSet', state)


def _lineset_constructor(loader, node):
    from .astro.lines.component import LineSet
    state = loader.construct_mapping(node, deep=True)
    if state.get('profile') is not None:
        profile, derivative = _restore_profile(state['profile'])
    else:
        definition = getattr(loader, 'components', {}).get(state['name'])
        if not isinstance(definition, LineSet):
            raise ValueError(f"Supply the custom LineSet {state['name']!r} through components=... when loading.")
        profile, derivative = definition.component._profile, definition.component._derivative
    setup = state['setup']
    lines = dict(setup['lines'])
    lines['position'] = np.asarray(lines['position'])*u.Unit(setup['unit'])
    result = LineSet(profile, lines,
                           shared=dict(setup['shared']),
                           parameters={key: dict(value) for key, value in setup['parameters']},
                           scale=setup['scale'], position=setup['position'],
                           derivative=derivative, name=state['name'],
                           linear_params=setup.get('linear_params')).component
    if state.get('kind') is not None:
        from .astro.lines.models import GaussianLines, LorentzianLines, VoigtLines
        classes = {cls.__name__: cls for cls in (GaussianLines, LorentzianLines, VoigtLines)}
        if state['kind'] not in classes:
            raise ValueError('Unknown saved ready-made line set.')
        result._model_class = classes[state['kind']]
    if set(result.param_names) != set(state['parameters']):
        raise ValueError('Saved line parameter names do not match the saved setup.')
    for name, value in state['parameters'].items():
        _restore_param(result, name, value)
    return result


def _function_representer(dumper, obj):
    if not obj.name:
        raise ValueError('Name custom components before saving, to identify their definitions at loading.')
    state = {'name': obj.name, 'profile': _profile_recipe(obj._function, obj._derivative), 'parameters': {
        name: _param_state(getattr(obj, name), dumper) for name in obj.param_names},
        'linear_params': list(obj.linear_params)}
    return dumper.represent_mapping('!prism.Component', state)


def _function_constructor(loader, node):
    from .component import Component
    state = loader.construct_mapping(node, deep=True)
    if state.get('profile') is not None:
        import inspect
        function, derivative = _restore_profile(state['profile'])
        names = tuple(inspect.signature(function).parameters)[1:]
    else:
        definitions = getattr(loader, 'components', {})
        definition = definitions.get(state['name'])
        if not isinstance(definition, Component):
            raise ValueError(f"Supply the custom Component {state['name']!r} through components=... when loading.")
        leaf = definition.component
        function, derivative, names = leaf._function, leaf._derivative, leaf.param_names
    if set(state['parameters']) != set(names):
        raise ValueError('Saved and supplied custom parameter names must match.')
    result = Component(function,
                       {name: state['parameters'][name]['value'] for name in names},
                       derivative=derivative, name=state['name'],
                       linear_params=state.get('linear_params', ())).component
    for name, value in state['parameters'].items():
        _restore_param(result, name, value)
    return result

def _native_representer(dumper, obj):
    if _is_response_pipe(obj) and not getattr(dumper, 'result_graph', False):
        state = _linear_operator_pipe_representer(dumper, obj)
        return state
    state = {'name': obj.name}
    if obj.op is None:
        state['component'] = obj.component
    else:
        state.update(op=obj.op, left=obj.left, right=obj.right)
    return dumper.represent_mapping('!prism.Model', state)


def _native_constructor(loader, node):
    from .composition import Model
    state = loader.construct_mapping(node, deep=True)
    if 'component' in state:
        from .composition import _component_view
        return _component_view(state['component'])
    result = Model(op=state['op'], left=state['left'], right=state['right'], name=state['name'])
    if result.op not in ('+', '-', '*', '/', '**', '|'):
        raise ValueError('Unsupported native model operation.')
    return result


def _compound_representer(dumper, obj):
    if _is_response_pipe(obj) and not getattr(dumper, 'result_graph', False):
        return _linear_operator_pipe_representer(dumper, obj)
    return dumper.represent_mapping('!prism.CompoundModel',
        {'_op': obj.op, '_left': obj.left, '_right': obj.right, '_name': obj.name})


def _compound_constructor(loader, node):
    import operator
    from astropy.modeling import fix_inputs
    mapping = loader.construct_mapping(node, deep=True)
    operations = {'+': operator.add, '-': operator.sub, '*': operator.mul,
                  '/': operator.truediv, '**': operator.pow, '|': operator.or_,
                  '&': operator.and_, 'fix_inputs': fix_inputs}
    op = mapping['_op']
    if op not in operations:
        raise ValueError(f'Unsupported model composition: {op!r}.')
    result = operations[op](mapping['_left'], mapping['_right'])
    result.name = mapping.get('_name')
    return result


# ---------------------------------------------------------------------------
# Linear-operator pipe models
# ---------------------------------------------------------------------------

def _linear_operator_pipe_representer(dumper, obj):
    """Persist source and response, using a session resource if available."""
    from .operators.storage import _operator_digest
    from scipy.sparse import csr_matrix
    operator = obj.right
    state = {'_source': obj.left, '_name': operator.name, '_model_name': obj.name}
    resource = getattr(dumper, 'operator_files', {}).get(id(operator))
    if resource is not None:
        state['_operator_file'] = {'path': resource['path'], 'fingerprint': resource['fingerprint']}
    elif operator.recipe.get('type') == 'instrument':
        state.update(_recipe=operator.recipe, _wave=operator._requested,
                     _fingerprint=_operator_digest(operator))
    else:
        matrix = csr_matrix(operator.matrix)
        state['_operator'] = dict(state={'kind': 'response', 'name': operator.name},
            x=operator.x, xout=operator.xout,
            matrix=dict(data=matrix.data, indices=matrix.indices, indptr=matrix.indptr, shape=matrix.shape))
    return dumper.represent_mapping('!prism.LinearOperatorPipe', state)


def _restore_instrument(recipe, wave, name, fingerprint):
    """Rebuild an archived response and verify it against the saved fingerprint."""
    from .operators.response import Response
    from .operators.storage import _legacy_state, _operator_digest
    legacy = 'flexible' in recipe or 'renormalize' in recipe
    if legacy and (recipe.get('renormalize') or not recipe.get('flexible', True)):
        raise ValueError('Renormalized or non-flexible legacy responses are no longer supported; rebuild the response.')
    operator = Response.from_instrument(recipe['instrument'], wave,
                                        redshift=recipe.get('redshift', recipe.get('z', 0.)), name=name)
    if fingerprint is None or _operator_digest(operator, _legacy_state(recipe) if legacy else None) != fingerprint:
        raise ValueError('Instrument calibration or response configuration differs from the saved session.')
    return operator


def _linear_operator_pipe_constructor(loader, node):
    """Rebuild the response and verify external resources/calibrations."""
    from pathlib import Path
    from scipy.sparse import csr_matrix
    from .operators.response import Response
    from .operators.storage import _load_operator
    mapping = loader.construct_mapping(node, deep=True)
    source = mapping['_source']
    name = mapping.get('_name', 'rsp')
    if '_operator_file' in mapping:
        resource = mapping['_operator_file']
        base = getattr(loader, 'base_path', None)
        path = Path(resource['path'])
        if not path.is_absolute():
            if base is None:
                raise ValueError('Relative operator files require loading through load_model(filename).')
            path = base/path
        operator, fingerprint = _load_operator(path)
        if fingerprint != resource['fingerprint']:
            raise ValueError(f'Operator resource differs from the saved session: {path}')
    elif '_operator' in mapping:
        payload = mapping['_operator']
        matrix = payload['matrix']
        x = payload['x'] if payload['x'] is not None else np.arange(matrix['shape'][1], dtype=float)
        operator = Response(csr_matrix((matrix['data'], matrix['indices'], matrix['indptr']),
                                       shape=tuple(matrix['shape'])),
                            getattr(x, 'value', x), getattr(payload['xout'], 'value', payload['xout']))
    elif mapping.get('_recipe', {}).get('type') == 'instrument' and '_wave' in mapping:
        operator = _restore_instrument(mapping['_recipe'], mapping['_wave'], name, mapping.get('_fingerprint'))
    else:
        raise ValueError('Cannot reconstruct an operator without a saved matrix, resource, or verified recipe.')
    operator.name = name
    result = source | operator
    result.name = mapping.get('_model_name')
    return result


# ---------------------------------------------------------------------------
# Native convolution operators
# ---------------------------------------------------------------------------

def _convolution_representer(dumper, obj):
    """Store the operator settings and parameters; a custom kernel is a named Component."""
    from .astro.kinematics import LOSVD
    from .astro.kinematics import _Shift
    if isinstance(obj, LOSVD):
        setup = {'moments': obj.moments, 'oversample': obj.oversample}
    elif isinstance(obj, _Shift):
        setup = {'axis': obj.axis, 'conserve': obj.conserve, 'oversample': obj.oversample}
    else:
        setup = {'kernel': obj.kernel, 'support': obj.support, 'coordinate': obj.coordinate,
                 'oversample': obj.oversample}
    state = {'kind': type(obj).__name__, 'name': obj.name, 'setup': setup, 'parameters': {
        name: _param_state(getattr(obj, name), dumper) for name in obj.param_names}}
    return dumper.represent_mapping('!prism.Convolution', state)


def _convolution_constructor(loader, node):
    from .operators.convolution import Convolution
    from .astro.kinematics import LOSVD
    state = loader.construct_mapping(node, deep=True)
    setup = state['setup']
    if state['kind'] == 'LOSVD':
        result = LOSVD(moments=setup['moments'], oversample=setup['oversample'], name=state['name'])
    elif state['kind'] in ('Shift', 'Redshift'):
        from .astro.kinematics import Shift, Redshift
        cls = Shift if state['kind'] == 'Shift' else Redshift
        result = cls(axis=setup['axis'], conserve=setup['conserve'], oversample=setup['oversample'],
                     name=state['name'])
    elif state['kind'] == 'Convolution':
        result = Convolution(setup['kernel'], setup['support'], coordinate=setup['coordinate'],
                             oversample=setup['oversample'], name=state['name'])
    else:
        raise ValueError(f"Unknown saved convolution operator: {state['kind']!r}.")
    if set(result.param_names) != set(state['parameters']):
        raise ValueError('Saved operator parameters do not match its setup.')
    for name, value in state['parameters'].items():
        _restore_param(result, name, value)
    return result


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register():
    """Register all prism models with the Astropy YAML loader/dumper."""
    from .astro.agn import BalmerContinuum, _Balmer
    from .models.empirical import FixedTemplate, Templates, BSpline, _Template, _Library, _Spline
    from .models.tabulated import Tabulated, _Grid
    for cls in (FixedTemplate, Templates, BSpline, BalmerContinuum, Tabulated):
        AstropyDumper.add_representer(cls, _native_representer)
    for cls in (_Template, _Library, _Spline, _Balmer, _Grid):
        AstropyDumper.add_representer(cls, _builtin_representer)
    AstropyLoader.add_constructor('!prism.NativeBuiltin', _builtin_constructor)
    from .composition import Model
    from .component import Component, _Function
    AstropyDumper.add_representer(Model, _native_representer)
    AstropyDumper.add_representer(Component, _native_representer)
    from .astro.lines.component import LineSet, _LineGroup
    AstropyDumper.add_representer(LineSet, _native_representer)
    from .astro.lines.models import GaussianLines, LorentzianLines, VoigtLines
    for cls in (GaussianLines, LorentzianLines, VoigtLines):
        AstropyDumper.add_representer(cls, _native_representer)
    AstropyDumper.add_representer(_LineGroup, _lineset_representer)
    AstropyLoader.add_constructor('!prism.LineSet', _lineset_constructor)
    # Read sessions written under the previous native name; emit LineSet only.
    AstropyLoader.add_constructor('!prism.LineComponent', _lineset_constructor)
    AstropyDumper.add_representer(_Function, _function_representer)
    AstropyLoader.add_constructor('!prism.Component', _function_constructor)
    AstropyLoader.add_constructor('!prism.Model', _native_constructor)
    AstropyDumper.add_representer(CompoundModel, _compound_representer)
    AstropyLoader.add_constructor('!prism.CompoundModel', _compound_constructor)
    AstropyLoader.add_constructor('!prism.LinearOperatorPipe', _linear_operator_pipe_constructor)
    from .operators.convolution import Convolution
    from .astro.kinematics import LOSVD
    from .astro.kinematics import Shift, Redshift
    for cls in (Convolution, LOSVD, Shift, Redshift):
        AstropyDumper.add_representer(cls, _convolution_representer)
    AstropyLoader.add_constructor('!prism.Convolution', _convolution_constructor)

    # Generic fallback for vanilla Astropy Fittable1DModel subclasses that
    # have no prism-specific representer.  Uses add_multi_representer so
    # that exact-match representers (prism models) take priority.
    from astropy.modeling import Model as AstropyModel, Fittable1DModel, Fittable2DModel
    AstropyDumper.add_multi_representer(AstropyModel, _astropy_model_representer)
    AstropyDumper.add_multi_representer(Fittable1DModel, _astropy_model_representer)
    AstropyDumper.add_multi_representer(Fittable2DModel, _astropy_model_representer)
    AstropyLoader.add_constructor('!prism.AstropyModel', _astropy_model_constructor)


register()
