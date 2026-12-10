"""Native one-dimensional model expressions with explicit Astropy adapters.

A Model owns an expression and references to its components, not another copy of
its parameters. Copies clone the complete graph. Numerical preparation belongs
to a fit/evaluation, so workers never share mutable prepared state.
"""
import copy
import numbers
from types import MappingProxyType
import operator
import numpy as np
from astropy import units as u
from astropy.modeling import Model as AstropyModel, CompoundModel
from astropy.modeling.models import Const1D

_OPERATIONS = {'+': operator.add, '-': operator.sub, '*': operator.mul,
               '/': operator.truediv, '**': operator.pow}


class Model:
    """A native spectral expression built from adapted components.

    Use ``Model.from_astropy(component)`` or convert a complete existing
    arithmetic expression. One-input components are spectra or factors;
    two-input components implement ``evaluate(x, flux, *parameters)`` and can
    appear only on the right of ``|``. These general transforms preserve the
    grid and use a numerical Jacobian. Native operators, such as Response,
    Convolution and LOSVD, choose their source grid for the requested
    coordinates and provide analytic or operator-local parameter derivatives;
    a Response carries explicit input/output grids and may be rectangular.

    Addition, subtraction, multiplication, division and powers preserve their
    parentheses. ``source | operator`` applies the operator after evaluating
    its source. Components retain identity; assemble first and copy the whole
    model to obtain an independent graph. Repeated component instances are
    rejected. Native fitters currently expect numeric data in consistent native
    units; ordinary evaluation also accepts Quantity coordinates.
    """
    n_inputs = 1
    n_outputs = 1
    col_fit_deriv = True
    fittable = True
    linear = False

    def __init__(self, component=None, *, op=None, left=None, right=None, name=None):
        from .component import _Function
        if op is None and not isinstance(component, (AstropyModel, _Function)):
            raise TypeError('Use Model.from_astropy(component) to construct a leaf.')
        if op is not None and (op not in (*_OPERATIONS, '|') or not isinstance(left, Model)):
            raise ValueError('Invalid native model expression.')
        object.__setattr__(self, 'n_inputs', component.n_inputs if op is None else 1)
        object.__setattr__(self, 'component', component)
        object.__setattr__(self, 'op', op)
        object.__setattr__(self, 'left', left)
        object.__setattr__(self, 'right', right)
        object.__setattr__(self, '_name', name)
        components = tuple(self._walk())
        parameterized = [c for c in components if c.param_names]
        if len({id(c) for c in parameterized}) != len(parameterized):
            raise ValueError('Repeated component instances are ambiguous; use independent components.')
        owners = {}
        for index, leaf in enumerate(components):
            for local in leaf.param_names:
                parameter = getattr(leaf, local)
                if parameter.size != 1:
                    raise ValueError('Native spectral composition requires scalar parameters.')
                key = local if len(components) == 1 else f'{local}_{index}'
                owners[key] = (leaf, local)
        object.__setattr__(self, '_components', components)
        object.__setattr__(self, '_owners', owners)
        object.__setattr__(self, 'param_names', tuple(owners))

    @classmethod
    def from_astropy(cls, model):
        """Adapt a leaf or arithmetic expression, retaining parameter identity.

        Parameters
        ----------
        model : astropy.modeling.Model or Model
            A one-output model with scalar parameters. Two-input leaves are
            profile transforms, not spectral source components. Unsupported
            Astropy operators are rejected instead of retained opaquely.
        """
        from .interop.astropy import _from_astropy
        return _from_astropy(model, cls)

    def _walk(self):
        if self.op is None:
            yield self.component
        else:
            yield from self.left._walk()
            if isinstance(self.right, Model):
                yield from self.right._walk()
            else:
                yield self.right

    def _expressions(self):
        yield self
        if self.op is not None:
            yield from self.left._expressions()
            if isinstance(self.right, Model):
                yield from self.right._expressions()

    def _spectrum(self):
        if self.op is None and self.component.n_inputs != 1:
            raise TypeError('A two-input transform must follow a spectrum with |.')

    @staticmethod
    def _operand(value):
        if isinstance(value, Model):
            value._spectrum()
            return value
        if isinstance(value, AstropyModel):
            result = Model.from_astropy(value)
            result._spectrum()
            return result
        if isinstance(value, (numbers.Real, u.Quantity)):
            if np.ndim(value) or not np.isfinite(value):
                raise ValueError('Model constants must be finite scalars.')
            return Model.from_astropy(Const1D(value, fixed={'amplitude': True}))
        raise TypeError('Combine adapted models or finite scalar constants.')

    def _binary(self, other, op, reverse=False):
        self._spectrum()
        other = self._operand(other)
        left, right = (other, self) if reverse else (self, other)
        return Model(op=op, left=left, right=right)

    def __add__(self, other): return self._binary(other, '+')
    def __radd__(self, other): return self._binary(other, '+', True)
    def __sub__(self, other): return self._binary(other, '-')
    def __rsub__(self, other): return self._binary(other, '-', True)
    def __mul__(self, other): return self._binary(other, '*')
    def __rmul__(self, other): return self._binary(other, '*', True)
    def __truediv__(self, other): return self._binary(other, '/')
    def __rtruediv__(self, other): return self._binary(other, '/', True)
    def __pow__(self, other): return self._binary(other, '**')
    def __rpow__(self, other): return self._binary(other, '**', True)
    def __neg__(self): return self * -1

    def __or__(self, other):
        from .operators.native import _Operator
        self._spectrum()
        general = isinstance(other, Model) and other.op is None and other.component.n_inputs == 2
        if not isinstance(other, _Operator) and not general:
            raise TypeError('Use a linear operator or an adapted evaluate(x, flux, *parameters) transform.')
        return Model(op='|', left=self, right=other)

    def __getattr__(self, name):
        owners = self.__dict__.get('_owners', {})
        if name in owners:
            component, local = owners[name]
            return getattr(component, local)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        owners = self.__dict__.get('_owners', {})
        if name in owners:
            component, local = owners[name]
            setattr(component, local, value)
        else:
            object.__setattr__(self, name, value)

    @property
    def name(self):
        return self.component.name if self.op is None else self._name

    @name.setter
    def name(self, value):
        if self.op is None:
            self.component.name = value
        else:
            self._name = value

    @property
    def submodel_names(self):
        return tuple(component.name for component in self._components)

    @property
    def n_submodels(self):
        return len(self._components)

    @property
    def components(self):
        """Read-only mapping to live components, without expanding the algebra.

        Unique nonempty names are keys; unnamed or duplicate-name components
        use their integer position. Source leaves are native Model views with
        the same parameters and the complete parent as evaluation context.
        Linear operators retain their public operator interface and flux action.
        """
        from .operators.native import _Operator
        names = self.submodel_names
        components = {}
        for index, leaf in enumerate(self._components):
            name = leaf.name
            key = name if isinstance(name, str) and name and names.count(name) == 1 else index
            if isinstance(leaf, _Operator):
                view = leaf
            else:
                view = _component_view(leaf)
                view._evaluation_parent = getattr(self, '_evaluation_parent', self)
            components[key] = view
        return MappingProxyType(components)

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self._components[key]
        matches = [component for component in self._components if component.name == key]
        if len(matches) != 1:
            raise KeyError(f'Expected one component named {key!r}; found {len(matches)}.')
        return matches[0]

    @property
    def params(self):
        """Read-only mapping of names to the live, editable parameters.

        Keys follow ``param_names``, including component suffixes in compound
        expressions. Values are the same objects exposed by attribute access;
        edit their ``value``, ``bounds``, ``fixed`` or ``link`` fields.
        """
        return MappingProxyType({name: getattr(component, local)
                                 for name, (component, local) in self._owners.items()})

    @property
    def linear_params(self):
        """Parameters on which the whole expression depends linearly.

        The model is then affine in them, f = f0 + sum_i p_i * g_i(x), with f0
        and g_i independent of these parameters. Leaves declare their own
        linear parameters; the expression keeps them through +, -, the
        numerator of /, the source of an operator (operators act linearly on
        their input) and a product with a factor that has no free linear
        parameters. Denominators and powers make them non-linear.

        Raises
        ------
        ValueError
            When both factors of a product have free linear parameters: the
            product is bilinear and either side, but not both, can be solved
            linearly. Choose them explicitly in the fitter.
        """
        names = {(id(leaf), local): key for key, (leaf, local) in self._owners.items()}
        return tuple(names[id(leaf), local] for leaf, local in _linear_leaves(self))

    @property
    def parameters(self):
        return np.array([getattr(self, name).value for name in self.param_names], dtype=float)

    @parameters.setter
    def parameters(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.param_names),):
            raise ValueError('Parameter vector does not match the native model.')
        for name, value in zip(self.param_names, values):
            getattr(self, name).value = value

    @property
    def fixed(self):
        return MappingProxyType({name: getattr(self, name).fixed for name in self.param_names})

    @property
    def tied(self):
        return MappingProxyType({name: getattr(self, name).tied for name in self.param_names})

    @property
    def bounds(self):
        return MappingProxyType({name: getattr(self, name).bounds for name in self.param_names})

    @property
    def has_tied(self):
        return any(getattr(self, name).tied for name in self.param_names)

    @property
    def covariance(self):
        return getattr(self, '_param_cov', None)

    @covariance.setter
    def covariance(self, value):
        self._param_cov = None if value is None else np.asarray(value)

    def copy(self):
        from .parameters import _encode_links, _restore_links
        links = _encode_links(self)
        result = copy.deepcopy(self)
        if links:
            _restore_links(result, links)
        return result

    def __call__(self, x, flux=None):
        from .fitting.utils import apply_tied
        if self.op is None and self.component.n_inputs == 2:
            if flux is None:
                raise TypeError('A profile transform requires x and flux, or source | transform.')
            apply_tied(getattr(self, '_evaluation_parent', self))
            return self.component(x, flux)
        if flux is not None:
            raise TypeError('A spectral model accepts one coordinate array.')
        from .fitting.evaluation import _CompositeEvaluation
        apply_tied(getattr(self, '_evaluation_parent', self))
        scalar = np.ndim(x) == 0
        result = _CompositeEvaluation(self, np.atleast_1d(x), ordinary=True)(self.parameters)
        return result[0] if scalar else result

    def evaluate(self, x, *parameters):
        from .fitting.evaluation import _CompositeEvaluation
        return _CompositeEvaluation(self, x)(np.asarray(parameters))

    @property
    def fit_deriv(self):
        # An ordinary model's parameter derivatives do not describe its action
        # on an input profile. Do not silently omit operator/source derivatives.
        from .operators.native import _Operator
        if any(node.op == '**' for node in self._expressions()):
            return None
        for component in self._components:
            if isinstance(component, _Operator):
                continue    # native operators always provide their parameter derivatives
            if component.n_inputs == 2 or (hasattr(component, 'get_matrix') and component.param_names):
                return None
            if component.param_names and not callable(component.fit_deriv):
                return None
        def derivative(x, *parameters):
            from .fitting.evaluation import _CompositeEvaluation
            return _CompositeEvaluation(self, x).fit_deriv(np.asarray(parameters))
        return derivative

    @property
    def expression(self):
        from .display import get_model_expression
        return get_model_expression(self)

    def show(self, mode='auto', option=None):
        from .display import show_model
        return show_model(self, mode=mode, option=option)

    def _repr_html_(self):
        from .display import format_model_html
        return format_model_html(self)

    def save(self, filename, overwrite=False, parfilter=None, std=True, model=True,
             operator_file=None, **custom_exts):
        from .io import model_to_fits
        return model_to_fits(self, filename, overwrite=overwrite, parfilter=parfilter,
                             std=std, model_def=model, operator_file=operator_file, **custom_exts)

    to_fits = save

    def __repr__(self):
        if self.op is None:
            return f'Model({self.name or type(self.component).__name__})'
        right = repr(self.right) if isinstance(self.right, Model) else self.right.name or type(self.right).__name__
        return f'({self.left!r} {self.op} {right})'


def _is_compound(model):
    return isinstance(model, CompoundModel) or isinstance(model, Model) and model.op is not None


def _linear_leaves(node):
    """(leaf, local name) pairs on which the expression `node` is affine."""
    if node.op is None:
        leaf = node.component
        names = getattr(leaf, 'linear_params', None)
        if names is None:     # Astropy leaves flag linearity in all parameters
            names = leaf.param_names if getattr(leaf, 'linear', False) else ()
        return [(leaf, name) for name in names]

    left = _linear_leaves(node.left)
    if node.op == '|':
        return left             # the operator is linear in its source; its parameters are not
    right = _linear_leaves(node.right)
    if node.op in ('+', '-'):
        return left + right
    if node.op == '/':
        return left             # the denominator cannot depend on numerator parameters
    if node.op == '*':
        if _free(left) and _free(right):
            raise ValueError(
                'Both factors of a product have free linear parameters: '
                f'{_local_names(_free(left))} and {_local_names(_free(right))}. The product is bilinear; '
                'pass the parameters to solve linearly to the fitter explicitly.')
        return right if _free(right) else left
    return []                   # '**'


def _free(pairs):
    """Linear candidates that a fit would vary: neither fixed nor linked."""
    return [(leaf, name) for leaf, name in pairs
            if not getattr(leaf, name).fixed and not getattr(leaf, name).tied]


def _local_names(pairs):
    counts = {}
    for leaf, _ in pairs:
        counts[leaf.name or type(leaf).__name__] = counts.get(leaf.name or type(leaf).__name__, 0) + 1
    return ', '.join(f'{name} ({count})' for name, count in counts.items())


def _component_view(component):
    """Retain a component's public model type in live and restored views."""
    cls = getattr(component, '_model_class', Model)
    view = cls.__new__(cls)
    Model.__init__(view, component=component)
    return view
