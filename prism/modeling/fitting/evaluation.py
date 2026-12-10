"""Prepared numerical evaluation shared by the SciPy and Sherpa adapters."""

import numpy as np
from ..operators.native import _Operator
from .utils import _analytic_jacobian_parameter_major


class _ModelEvaluation:
    """Prepared evaluation of one model on one grid.

    Native expressions use ``_CompositeEvaluation``; other Astropy models keep
    their own evaluation and derivative. Parameter constraints and final model
    updates remain the fitter's concern.
    """

    def __new__(cls, model, x):
        from ..composition import Model
        if isinstance(model, Model):
            return _CompositeEvaluation(model, x)
        return super().__new__(cls)

    def __init__(self, model, x):
        self.model = model
        self.x = x
        self.stateless = False

    def __call__(self, parameters):
        return self.model(self.x)

    def fit_deriv(self, parameters):
        return self.model.fit_deriv(self.x, *parameters)


from dataclasses import dataclass


@dataclass
class _EvaluationNode:
    op: str | None
    x: object
    indices: object = None
    select: object = None
    component: object = None
    left: object = None
    right: object = None
    operator: object = None
    right_indices: object = None
    linear: bool = False
    function: object = None
    terms: object = None


class _CompositeEvaluation:
    """Prepare one native expression; keep operator action explicit.

    Numeric kernels receive a parameter vector. Ordinary evaluation uses the
    public leaf adapter for units, but traverses exactly the same expression.
    Fixed linear operators transform Jacobian columns in a single block.
    Parameterized operators and general transforms use a whole-model numerical
    Jacobian rather than omitting their input or parameter sensitivities.
    """
    def __init__(self, model, x, ordinary=False):
        from ..composition import Model
        if np.ndim(x) != 1:
            raise ValueError('A native spectral model requires a one-dimensional coordinate grid.')
        self.model = model
        self.ordinary = ordinary
        self.stateless = not model.has_tied and all(
            type(c).__module__.startswith(('astropy.modeling.', 'prism.modeling.')) for c in model._components)
        self.analytic = model.fit_deriv is not None
        self.source = None
        self.derivatives = None
        identities = {id(getattr(model, name)): index for index, name in enumerate(model.param_names)}
        if len(identities) != len(model.param_names):
            raise ValueError('Repeated parameter identities are ambiguous in the native model.')
        self.root = self._prepare(model, x, identities)
        self.needs_values = self._needs_values(self.root)

    @staticmethod
    def _selector(indices):
        if len(indices) and np.array_equal(indices, np.arange(indices[0], indices[-1]+1)):
            return slice(int(indices[0]), int(indices[-1])+1)
        return indices

    def _prepare(self, model, x, identities):
        from ..composition import _OPERATIONS
        node = _EvaluationNode(model.op, x)
        if model.op is None:
            component = model.component
            if not self.ordinary and hasattr(x, 'unit'):
                units = component.input_units or {}
                unit = units.get(component.inputs[0])
                equivalencies = (component.input_units_equivalencies or {}).get(component.inputs[0], [])
                node.x = x.value if unit is None else x.to_value(unit, equivalencies=equivalencies)
            indices = np.array([identities[id(getattr(component,n))] for n in component.param_names], dtype=int)
            node.indices = indices
            node.select = self._selector(indices)
            node.component = component._prepare_grid(node.x) if hasattr(component, '_prepare_grid') else component
            return node
        if model.op == '|':
            response = model.right
            if isinstance(response, _Operator):
                # Operators choose the source grid for the requested output.
                action = response._prepare_grid(getattr(x, 'value', x))
                grid = action.x*x.unit if hasattr(x, 'unit') else action.x
                left = self._prepare(model.left, grid, identities)
                right = np.array([identities[id(getattr(response,n))] for n in response.param_names], dtype=int)
                node.left = left
                node.operator = action
                node.right_indices = right
                node.linear = True
                node.indices = np.sort(np.r_[left.indices, right])
                return node
            else:
                # General profile transforms receive coordinates and the full
                # source spectrum. This contract preserves the requested grid.
                left = self._prepare(model.left, x, identities)
                right = np.array([identities[id(getattr(response.component,n))]
                                  for n in response.component.param_names], dtype=int)
                node.left = left
                node.operator = response.component
                node.right_indices = right
                node.linear = False
            node.indices = np.sort(np.r_[left.indices, right])
            return node
        left = self._prepare(model.left, x, identities)
        right = self._prepare(model.right, x, identities)
        indices = np.sort(np.r_[left.indices, right.indices])
        node.left = left
        node.right = right
        node.indices = indices
        node.function = _OPERATIONS[model.op]
        if model.op in ('+', '-'):
            # Flatten nested sums: one derivative block per signed term.
            terms = []
            for child,sign in [(left,1), (right,1 if model.op == '+' else -1)]:
                if child.terms is None:
                    terms.append((child, sign))
                else:
                    terms.extend((term, sign*s) for term,s in child.terms)
            node.terms = terms
        return node

    @staticmethod
    def _needs_values(node):
        if node.op is None:
            return False
        if node.op == '|':
            # Derivatives with respect to operator parameters act on the source values.
            return bool(node.linear and len(node.right_indices)) or _CompositeEvaluation._needs_values(node.left)
        return node.op not in ('+','-') or _CompositeEvaluation._needs_values(node.left) or _CompositeEvaluation._needs_values(node.right)

    @staticmethod
    def _fold(node, values, p):
        # One operator action for spectra and for source Jacobian columns.
        return node.operator.apply(values, *p[node.right_indices])

    def _value(self, node, p, cache):
        op = node.op
        if op is None:
            component = node.component
            result = component(node.x) if self.ordinary else component.evaluate(node.x, *p[node.select])
        elif op == '|':
            source = self._value(node.left, p, cache)
            if node.linear:
                result = self._fold(node, source, p)
            else:
                transform = node.operator
                result = transform(node.x, source) if self.ordinary else transform.evaluate(node.x, source, *p[node.right_indices])
                if np.shape(result) != np.shape(source):
                    raise ValueError('A general profile transform must preserve its input grid and shape.')
        else:
            left = self._value(node.left, p, cache)
            right = self._value(node.right, p, cache)
            with np.errstate(divide='raise', invalid='raise', over='raise'):
                result = node.function(left, right)
        if cache is not None:
            cache[id(node)] = result
        return result

    def __call__(self, parameters):
        return self._value(self.root, parameters, None)

    @staticmethod
    def _rows(indices, wanted):
        """Global parameter indices of the derivative rows to compute."""
        return indices if wanted is None else indices[wanted[indices]]

    def _derivative(self, node, p, values, wanted):
        # Rows follow self._rows(node.indices, wanted): sorted global indices.
        rows = self._rows(node.indices, wanted)
        if node.op is None:
            component = node.component
            if not len(rows):
                return np.empty((0, len(node.x)))
            full = _analytic_jacobian_parameter_major(component, component.fit_deriv(node.x, *p[node.select]))
            keep = None if wanted is None else wanted[node.indices]
            # Return the leaf's own array when all rows are kept (no copy).
            return full if keep is None or keep.all() else full[keep]
        if node.op == '|':
            source = self._derivative(node.left, p, values, wanted)
            # One operator action for all requested source columns at once.
            folded = self._fold(node, source.T, p).T if len(source) else np.empty((0, len(node.x)))
            operator_rows = self._rows(node.right_indices, wanted)
            if not len(operator_rows):
                return folded
            # Chain rule for source parameters; operator parameters act on the source.
            result = np.empty((len(rows), folded.shape[1]))
            result[np.searchsorted(rows, self._rows(node.left.indices, wanted))] = folded
            derivative = node.operator.derivative(values[id(node.left)], *p[node.right_indices])
            selected = slice(None) if wanted is None else wanted[node.right_indices]
            result[np.searchsorted(rows, operator_rows)] = derivative[selected]
            return result
        result = np.empty((len(rows), len(node.x)))
        if node.terms is not None:
            for term, sign in node.terms:
                block = np.searchsorted(rows, self._rows(term.indices, wanted))
                result[block] = self._derivative(term, p, values, wanted)
                if sign < 0:
                    result[block] *= -1
            return result
        left, right = node.left, node.right
        a, b = values[id(left)], values[id(right)]
        ja, jb = self._derivative(left, p, values, wanted), self._derivative(right, p, values, wanted)
        slot_a = np.searchsorted(rows, self._rows(left.indices, wanted))
        slot_b = np.searchsorted(rows, self._rows(right.indices, wanted))
        if node.op == '*':
            result[slot_a] = ja*b
            result[slot_b] = jb*a
        elif node.op == '/':
            result[slot_a] = ja/b
            result[slot_b] = -jb*a/b**2
        return result

    def fit_deriv(self, parameters, rows=None):
        """Analytic Jacobian, shape (n_parameters, n_coordinates).

        rows : array_like of bool, optional
            Parameters whose derivative rows to compute; the others are zero.
            Unrequested source columns are not propagated through operators.
        """
        if not self.analytic:
            raise NotImplementedError('Use a whole-model numerical Jacobian for this transform/expression.')
        values = {}
        if self.needs_values:
            self._value(self.root, parameters, values)
        wanted = None if rows is None else np.asarray(rows, dtype=bool)
        derivative = self._derivative(self.root, parameters, values, wanted)
        if wanted is None:
            return derivative
        result = np.zeros((len(parameters), len(self.root.x)))
        result[self._rows(self.root.indices, wanted)] = derivative
        return result
