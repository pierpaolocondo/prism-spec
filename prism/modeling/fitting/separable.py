"""Separable least squares: variable projection over linear parameters.

For a model that is affine in a block of parameters p,

    f(x; theta, p) = f0(x; theta) + D(x; theta) p,

the weighted residual r = W (f - y) is minimized over p exactly, for every
value of the remaining parameters theta (Golub & Pereyra 1973):

    p*(theta) = argmin_{lower <= p <= upper} || W D p - W (y - f0) ||,

so the outer optimizer only explores theta. The design matrix D is the block
of the model Jacobian for p, and f0 = f - D p. The outer Jacobian is the
Kaufman (1975) approximation: the theta derivatives of W f at p*, projected
orthogonally to the columns of W D whose coefficients are not at a bound.
"""

import numpy as np
from numpy.linalg import LinAlgError
from scipy import linalg, optimize

from ..composition import Model, _is_compound
from .constraints import _box_bounds
from .evaluation import _CompositeEvaluation
from .extension import _attach_covariance, _resolve_max_evaluations
from .problem import _FitProblem
from .scipyfit import ScipyFitter
from .utils import _reduce_tied_analytic_jacobian

__all__ = ['SeparableTRF']


def _project_from_linear_span(design, jacobian):
    """Remove from the Jacobian columns their component in the span of design."""
    if design.size == 0:
        return jacobian
    # Dependent or zero profiles must not create extra projection directions.
    u, singular, _ = np.linalg.svd(design, full_matrices=False)
    if singular.size == 0 or singular[0] == 0:
        return jacobian
    cutoff = max(design.shape)*np.finfo(singular.dtype).eps*singular[0]
    basis = u[:, singular > cutoff]
    return jacobian - basis @ (basis.T @ jacobian)


def _solve_linear(design, target, lower, upper):
    """Bounded linear least squares: min ||design p - target||, lower <= p <= upper.

    Non-negativity alone uses Lawson-Hanson NNLS; general finite bounds use
    bounded-variable least squares; no bounds use an SVD solution.
    """
    if np.all(np.isneginf(lower)) and np.all(np.isposinf(upper)):
        return np.linalg.lstsq(design, target, rcond=None)[0]
    if np.all(lower == 0) and np.all(np.isposinf(upper)):
        try:
            return _nnls(design, target)
        except (LinAlgError, RuntimeError):
            pass    # Rank-deficient design or NNLS iteration limit: BVLS solves the same problem
    return optimize.lsq_linear(design, target, bounds=(lower, upper), method='bvls').x


def _nnls(design, target):
    """Non-negative least squares on the triangular factor of a tall design.

    With S the column norms of D, D S^-1 = Q R and

        || D p - b ||^2 = || R (S p) - Q^T b ||^2 + const,

    so NNLS runs on the n x n system instead of the m x n one. R comes from
    the Cholesky factor of the Gram matrix of the scaled columns, and
    Q^T b = R^-T (D S^-1)^T b. Unit-norm columns keep the Gram matrix far
    better conditioned than raw template fluxes, and positive scales preserve
    p >= 0. A Gram matrix that is not numerically positive definite raises
    LinAlgError. Scaled coefficients below sqrt(eps) of the largest are
    rounding noise of the reduction and are returned at their bound, zero.
    """
    m, n = design.shape
    if m <= 2*n:
        return optimize.nnls(design, target)[0]
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0] = 1.
    scaled = design/norms
    factor = linalg.cholesky(scaled.T @ scaled, lower=False, check_finite=False)
    projected = linalg.solve_triangular(factor, scaled.T @ target, trans='T', check_finite=False)
    solution = optimize.nnls(factor, projected)[0]
    solution[solution < np.sqrt(np.finfo(float).eps)*solution.max(initial=0.)] = 0.
    return solution/norms


def _linear_names(model, linear_params):
    """Resolve the requested linear block to model parameter names."""
    if linear_params in (None, 'auto'):
        if isinstance(model, Model):
            return model.linear_params
        # Astropy expressions: leaves flag linearity in all their parameters.
        leaves = [model[i] for i in range(model.n_submodels)] if _is_compound(model) else [model]
        suffix = _is_compound(model)
        return tuple(f'{name}_{i}' if suffix else name
                     for i, leaf in enumerate(leaves) if getattr(leaf, 'linear', False)
                     for name in leaf.param_names)
    names = (linear_params,) if isinstance(linear_params, str) else tuple(linear_params)
    unknown = [name for name in names if name not in model.param_names]
    if unknown:
        raise ValueError(f'Unknown linear parameters: {unknown}. Available: {list(model.param_names)}.')
    return names


class _Separation:
    """Linear/non-linear partition of one prepared fit problem.

    Free-vector positions: ``linear`` for p, ``nonlinear`` for theta. All
    arrays are weighted and restricted to the fitted samples.
    """

    def __init__(self, problem, names, penalties=()):
        self.problem = problem
        model, parameters = problem.model, problem.parameters
        free_names = [parameters.names[index] for index in parameters.free]
        self.linear = np.array([k for k, name in enumerate(free_names) if name in names], dtype=int)
        self.nonlinear = np.array([k for k, name in enumerate(free_names) if name not in names], dtype=int)
        bounds = _box_bounds(model, parameters)
        self.lower, self.upper = bounds[self.linear, 0], bounds[self.linear, 1]
        self.outer_bounds = bounds[self.nonlinear]
        self.tied = np.zeros(len(model.parameters), dtype=bool)
        for _, section, _ in parameters.tied:
            self.tied[section] = True
        evaluation = problem.evaluation
        self.rows = isinstance(evaluation, _CompositeEvaluation)
        self.analytic = evaluation.analytic if self.rows else callable(getattr(model, 'fit_deriv', None))
        self.values = parameters.values.copy()      # current free vector, p included
        self._key = None

        # Quadratic penalties on p: extra residual rows P p, with P in linear-block order.
        rows = []
        for penalty in penalties:
            penalty_names, matrix = penalty.resolve(model)
            block = np.zeros((matrix.shape[0], len(self.linear)))
            for column, name in zip(matrix.T, penalty_names):
                position = free_names.index(name) if name in free_names else -1
                if position not in self.linear:
                    raise ValueError(f'Penalized parameter {name!r} is not a free linear parameter.')
                block[:, np.flatnonzero(self.linear == position)[0]] = column
            rows.append(block)
        self._penalties = rows                       # unscaled; see scale_penalties
        self.requested = [penalty.delta for penalty in penalties]       # numbers or 'auto'
        self.deltas = [None if delta == 'auto' else delta for delta in self.requested]
        self.penalty = np.empty((0, len(self.linear)))

    def weighted(self, array):
        weights = self.problem.weights
        return array if weights is None else array*(weights if array.ndim == 1 else weights[:, None])

    def model(self, values):
        """Weighted model on the fitted samples."""
        problem = self.problem
        return self.weighted(problem.evaluation(problem.update(values))[problem.select])

    def jacobian(self, values, positions):
        """Weighted, sample-major derivatives for free-vector positions."""
        problem = self.problem
        parameters = problem.update(values)
        if self.analytic:
            if self.rows:
                # Only these rows and the links feeding them pass through operators.
                wanted = self.tied.copy()
                wanted[problem.parameters.free[positions]] = True
                full = problem.evaluation.fit_deriv(parameters, wanted)
            else:
                full = problem.evaluation.fit_deriv(parameters)
            full = _reduce_tied_analytic_jacobian(problem.model, full)
            block = full[problem.parameters.free[positions]][:, problem.select].T
            return self.weighted(block)
        # f is affine in the linear block: one exact difference per column.
        base = self.model(values)
        columns = []
        for position in positions:
            trial = values.copy()
            trial[position] += 1.
            columns.append(self.model(trial) - base)
        self.problem.update(values)
        return np.column_stack(columns) if columns else np.empty((len(base), 0))

    def design(self, values):
        """Weighted model, design matrix W D and offset W f0 at these values."""
        model = self.model(values)
        design = self.jacobian(values, self.linear)
        return model, design, model - design @ values[self.linear]

    def check_affine(self):
        """Verify f(p + dp) = f(p) + D dp for the declared block and the current links."""
        values = self.values
        model, design, _ = self.design(values)
        step = values.copy()
        step[self.linear] += 0.37*(np.abs(values[self.linear]) + 1.)
        predicted = model + design @ (step[self.linear] - values[self.linear])
        actual = self.model(step)
        self.problem.update(values)
        scale = max(1., float(np.max(np.abs(actual))))
        if np.max(np.abs(actual - predicted)) > 1e-8*scale:
            raise ValueError(
                'The model is not affine in the declared linear parameters under the current links. '
                'Use affine links such as amp2 = 0.33*amp1, or declare fewer linear parameters.')

    def scale_penalties(self):
        """Express penalties in units of the typical weight, fixed at the start values.

        Each penalty divides by s = median|W y| / median|W D_k| over its
        columns k, the weight that turns a typical column into the data level.
        This is pPXF's normalization of data and templates to unit median, so
        smoothness(delta) matches regul = 1/delta.
        """
        if not self._penalties:
            return
        _, design, _ = self.design(self.values)
        data = np.median(np.abs(self.weighted(self.problem.y)))
        self.penalty_scales = []
        for block in self._penalties:
            columns = np.any(block != 0, axis=0)
            scale = data/np.median(np.abs(design[:, columns]))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('Penalty scale undefined: data or penalized columns have zero median.')
            self.penalty_scales.append(scale)
        self.set_deltas(self.deltas)

    def set_deltas(self, deltas):
        """Penalty rows P = R / (delta s); a None delta removes that penalty."""
        self.deltas = list(deltas)
        blocks = [block/(scale*delta) for block, scale, delta in zip(self._penalties, self.penalty_scales, deltas)
                  if delta is not None]
        self.penalty = np.vstack(blocks) if blocks else np.empty((0, len(self.linear)))
        self._key = None

    def solve(self, theta):
        """Solve p*(theta); return the weighted residual W (f - y)."""
        key = np.asarray(theta, dtype=float).tobytes()
        if key != self._key:
            values = self.values.copy()
            values[self.nonlinear] = theta
            _, design, offset = self.design(values)
            # Penalty rows extend the system: [W D; P] p ~ [W (y - f0); 0].
            design = np.vstack([design, self.penalty])
            target = np.r_[self.weighted(self.problem.y) - offset, np.zeros(len(self.penalty))]
            values[self.linear] = _solve_linear(design, target, self.lower, self.upper)
            self.values, self._design, self._key = values, design, key
            self.residual = design @ values[self.linear] - target
        return self.residual

    def outer_jacobian(self, theta):
        """Kaufman projection of the theta derivatives at p*(theta)."""
        self.solve(theta)
        derivative = self.jacobian(self.values, self.nonlinear)
        derivative = np.vstack([derivative, np.zeros((len(self.penalty), derivative.shape[1]))])
        p = self.values[self.linear]
        inside = (p > self.lower) & (p < self.upper)
        return _project_from_linear_span(self._design[:, inside], derivative)


class SeparableTRF(ScipyFitter):
    """Trust Region Reflective fit with the linear parameters solved exactly.

    Variable projection: at each trial of the non-linear parameters theta, the
    linear parameters p minimize the weighted residual by bounded linear least
    squares; the outer TRF optimizer sees only theta. Fewer, better
    conditioned outer parameters usually converge in fewer steps, and the
    linear block cannot stall far from its optimum.

    Parameters
    ----------
    linear_params : {'auto'} or iterable of str, optional
        Parameters solved linearly. 'auto' (default) uses
        ``Model.linear_params``, which raises for bilinear products; Astropy
        leaves with ``linear = True`` contribute all their parameters.
    penalty : penalty or list of penalties, optional
        Quadratic penalties on free linear parameters, such as
        ``smoothness(...)``, added to chi2 as extra residual rows of the linear
        system. ``fit_info['stat']`` stays chi2 and ``fit_info['penalty']``
        holds the added term; the covariance includes the penalty as a
        Gaussian prior.
    ftol, xtol, gtol : float, optional
        Outer ``least_squares`` tolerances, as in TRF. Default 1e-10.
    covariance : bool, optional
        Estimate the covariance of all free parameters, linear included, from
        the full Jacobian at the solution. Linear parameters held at a bound by
        the inner solve are treated as fixed there, with zero variance, as for
        template weights at zero. Default True.
    **kwargs
        Further ``least_squares`` options for the outer problem.

    Notes
    -----
    The model must be affine in the linear block, f = f0 + D p, under the
    current links; this is checked once per fit. Bounds on p are honoured:
    non-negative blocks use NNLS, other finite bounds BVLS. The design matrix D
    is the analytic Jacobian block for p, with one evaluation of all its
    columns per trial; without analytic derivatives it is built by exact
    differences and the outer Jacobian is numerical. The outer analytic
    Jacobian is Kaufman's approximation, projected orthogonally to the
    columns of D whose coefficients are inside their bounds; it omits a term
    proportional to the residual. Joint fits of several datasets are not
    supported yet.
    """

    def __init__(self, linear_params='auto', penalty=None, ftol=1e-10, xtol=1e-10, gtol=1e-10,
                 covariance=True, verbose=False, **kwargs):
        super().__init__(method='trf', covariance=covariance, verbose=verbose,
                         ftol=ftol, xtol=xtol, gtol=gtol, **kwargs)
        self.linear_params = linear_params
        self.penalty = penalty

    def _fit_problem(self, problem, *, statistic='chi2', weighted=False, max_nfev=None, **kwargs):
        if not isinstance(problem, _FitProblem):
            raise NotImplementedError('SeparableTRF fits one dataset; joint separable fits are not supported yet.')
        model = problem.model
        penalties = () if self.penalty is None else (
            tuple(self.penalty) if isinstance(self.penalty, (list, tuple)) else (self.penalty,))
        separation = _Separation(problem, _linear_names(model, self.linear_params), penalties)
        n_linear, n_nonlinear = len(separation.linear), len(separation.nonlinear)

        if max_nfev is not None:
            kwargs['max_nfev'] = max_nfev
        budget = _resolve_max_evaluations(self, kwargs)
        options = {**self.fit_kwargs, **kwargs}
        options = {key: value for key, value in options.items() if key not in ('inplace', 'max_nfev', 'yerr')}
        requested = options.pop('jac', 'auto')
        if requested not in ('auto', '2-point', '3-point'):
            raise ValueError("SeparableTRF supports jac='auto', '2-point' or '3-point' for the outer problem.")

        if n_linear + n_nonlinear == 0:
            residual = separation.weighted(problem.evaluation(problem.update(separation.values))[problem.select]
                                           - problem.y)
            return self._finish(problem, separation, residual, None, statistic, weighted,
                                'none', 0, True, 'No free parameters', 0, 0.)
        if n_linear == 0:
            raise ValueError('SeparableTRF found no free linear parameters; '
                             'declare linear_params or use a non-linear fitter.')
        separation.check_affine()
        separation.scale_penalties()
        if n_nonlinear and requested == 'auto' and separation.analytic:
            jac, label = separation.outer_jacobian, 'analytic'
        else:
            jac = label = '2-point' if requested == 'auto' else requested
        options.update(method='trf', jac=jac,
                       bounds=(separation.outer_bounds[:, 0], separation.outer_bounds[:, 1]))
        if budget is not None:
            options['max_nfev'] = budget

        def optimize_theta(theta):
            if n_nonlinear == 0:
                return separation.solve(np.empty(0)), None
            try:
                result = optimize.least_squares(separation.solve, theta, **options)
            except (LinAlgError, ValueError) as error:
                raise RuntimeError(f'SeparableTRF failed: {error}') from error
            return separation.solve(result.x), result

        theta = separation.values[separation.nonlinear]
        if 'auto' in separation.requested:
            residual, result = self._calibrate(separation, optimize_theta, theta)
        else:
            residual, result = optimize_theta(theta)
        if result is None:
            return self._finish(problem, separation, residual, None, statistic, weighted,
                                'none', 1, True, 'Linear least-squares solution.', 0, 0.)
        return self._finish(problem, separation, residual, result, statistic, weighted, label,
                            int(result.nfev), bool(result.success), getattr(result, 'message', ''),
                            int(result.status), float(getattr(result, 'optimality', np.nan)))

    @staticmethod
    def _calibrate(separation, optimize_theta, theta):
        """Choose automatic deltas: the smoothest fit within the chi2 tolerance.

        With chi2_0 from the unpenalized fit and N samples, accept
        chi2 <= chi2_0 (1 + sqrt(2 N)/N), the increase sqrt(2 N) of errors
        rescaled to chi2_0/N = 1. chi2 falls as delta grows, so a bisection in
        log10(delta) over [-6, 3] finds the boundary to 0.05 dex; every trial
        starts from the last accepted kinematics. A result at the strong end
        means the data are consistent with weights in the null space of the
        penalty, such as weights linear on the grid for order 2.
        """
        fixed = list(separation.deltas)
        automatic = [k for k, delta in enumerate(separation.requested) if delta == 'auto']

        def trial(log_delta, start):
            deltas = list(fixed)
            for k in automatic:
                deltas[k] = None if log_delta is None else 10.**log_delta
            separation.set_deltas(deltas)
            residual, result = optimize_theta(start)
            data = residual[:len(residual) - len(separation.penalty)]
            return float(data @ data), residual, result, separation.values.copy()

        chi2_0, *best = trial(None, theta)
        n = len(separation.problem.y)
        limit = chi2_0*(1 + np.sqrt(2*n)/n)
        accepted, rejected = 3., -6.             # log10(delta): weak and strong ends
        chi2, *found = trial(accepted, best[2][separation.nonlinear])
        if chi2 > limit:
            raise RuntimeError('Automatic delta: even delta = 1e3 exceeds the chi2 tolerance.')
        best = found
        while accepted - rejected > 0.05:
            middle = 0.5*(accepted + rejected)
            chi2, *found = trial(middle, best[2][separation.nonlinear])
            if chi2 <= limit:
                accepted, best = middle, found
            else:
                rejected = middle

        # Restore the accepted solution and its penalty rows.
        residual, result, values = best
        trial_deltas = list(fixed)
        for k in automatic:
            trial_deltas[k] = 10.**accepted
        separation.set_deltas(trial_deltas)
        separation.values = values
        separation.solve(values[separation.nonlinear])
        separation.chi2_limit = limit
        return separation.residual, result

    def _finish(self, problem, separation, residual, result, statistic, weighted, label,
                nfev, success, message, status, optimality):
        """Commit p and theta, then report the shared diagnostics."""
        values = separation.values
        covariance = None
        if self._estimate_covariance and values.size:
            # Linear coefficients held at a bound by the inner solve are fixed
            # there: they get zero variance and do not enter the inverse.
            p = values[separation.linear]
            varied = np.r_[separation.nonlinear,
                           separation.linear[(p > separation.lower) & (p < separation.upper)]].astype(int)
            try:
                if separation.analytic:
                    jacobian = separation.jacobian(values, varied)
                    # Penalty rows act as a Gaussian prior on p: they enter the curvature.
                    prior = np.zeros((len(separation.penalty), len(varied)))
                    for column, position in enumerate(varied):
                        match = np.flatnonzero(separation.linear == position)
                        if match.size:
                            prior[:, column] = separation.penalty[:, match[0]]
                    jacobian = np.vstack([jacobian, prior])
                else:
                    def weighted_model(subset):
                        trial = values.copy()
                        trial[varied] = subset
                        return separation.model(trial)
                    jacobian = optimize.approx_fprime(values[varied], weighted_model)
                    separation.problem.update(values)
                block = np.linalg.pinv(jacobian.T @ jacobian)
                covariance = np.zeros((values.size, values.size))
                covariance[np.ix_(varied, varied)] = 0.5*(block + block.T)
            except (LinAlgError, ValueError):
                covariance = None
        data = residual[:len(residual) - len(separation.penalty)]
        stat = float(data @ data)
        penalty = float(residual @ residual) - stat
        self.fit_info = {
            'success': success,
            'nfev': nfev,
            'message': message,
            'native_result': result,
            'param_cov': covariance,
            'cost': 0.5*(stat + penalty),
            'penalty': penalty,
            'penalty_scales': getattr(separation, 'penalty_scales', []),
            'deltas': list(separation.deltas),
            'stat': stat,
            'statmethod': statistic if weighted else 'leastsq',
            'nfree': values.size,
            'ndata': problem.ndata,
            'dof': problem.ndata - values.size,
            'optimality': optimality,
            'status': status,
            'n_linear': len(separation.linear),
            'n_nonlinear': len(separation.nonlinear),
            'outer_jacobian': label,
        }
        problem.finish(values)
        return _attach_covariance(problem.model, covariance)
