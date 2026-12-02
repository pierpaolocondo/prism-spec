"""Repeated optimization from explicitly controlled initial parameter values."""
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from astropy.modeling.fitting import Fitter

from .constraints import _box_bounds
from .data import _prepare_fit_data, _resolve_fit_inputs
from .extension import _attach_covariance, _fitter_covariance, _fitter_stdevs, _validate_spectral_inputs
from .joint import _JointFitMixin
from .multifit import MultiFitMixin
from .problem import _FitProblem
from .single import _SingleFitMixin

__all__ = ['FittingWithRestarts']


class FittingWithRestarts(_SingleFitMixin, _JointFitMixin, MultiFitMixin, Fitter):
    """Retain the best optimization from explicit uniform or custom restarts.

    Parameters
    ----------
    fitter : ScipyFitter or SherpaFitter
        Prism backend exposing the prepared-problem fitting interface.
    perturb : mapping or callable
        Mapping from free parameter names to full uniform interval widths,
        in the model's numeric units. Each interval is centered on the selected
        reference and intersected with the effective bounds, including linked
        bounds. Omitted parameters retain their reference value.
        Alternatively, perturb(center, rng) returns a mapping of absolute
        starting values. The center is a read-only mapping of free parameter
        values; rng is a NumPy Generator. Returned values must satisfy the
        effective bounds. Existing unambiguous model aliases are accepted.
        Callback center keys use the complete observed model's free names.
        Fixed and linked parameters cannot be overridden.
    nrestart : int, optional
        Additional fits after the original start. Default 4; zero performs
        only the original fit. The backend evaluation budget applies per fit.
    center : {'initial', 'best'}, optional
        Reference for perturbations. Default 'initial' retains the input
        parameters. 'best' uses the best converged attempt so far, retaining
        the initial reference until an attempt converges.
    seed : nonnegative int or None, optional
        Random seed. A target-specific stream makes multifit reproducible
        across worker counts and scheduling. Repeated calls with the same
        seed and target reuse the same stream.
    history : bool, optional
        Default False returns ordinary fit diagnostics. True adds numerical
        arrays in result.fit_info['restarts'] for cost, statistic, success,
        evaluations, incumbent selection, and cost improvement at each attempt.

    Notes
    -----
    Among finite attempts, converged solutions take precedence; their minimum
    backend cost wins. If none converges, the best finite incomplete solution
    retains success=False. If every attempt raises or has no finite solution,
    fitting raises. Numerical failures can be followed by further attempts;
    invalid perturbation specifications and unsupported solver options raise.
    Exact cost ties retain the earlier attempt. The nfev diagnostic counts total
    reported evaluations and is None if an optimization cannot report its work.

    Data, errors, weights and the fitted sample selection are fixed throughout
    the restarts. Covariance and parameters describe the selected attempt.
    Restart solutions assess optimization stability. Uncertainty estimation
    from simulated observations remains the responsibility of resampling tools.

    Put this fitter inside FittingWithOutlierRemoval to run restarts at every
    fixed clipping mask. Wrapping an outlier-removal fitter inside this class
    requires a separate common-score policy and is unsupported.

    Examples
    --------
    Uniform intervals have the specified full width, e.g. a width of 2
    explores one unit on each side of the reference.

    >>> from prism.modeling.fitting import TRF
    >>> fitter = FittingWithRestarts(TRF(), perturb={'a': 2.0}, seed=42)
    >>> # result = fitter(model, x, y, yerr=error)
    >>> # result = fitter.multifit(model, x, cube, nproc=4)

    Custom starts may mix reference-relative and absolute sampling.

    >>> def starts(center, rng):
    ...     return {'a': center['a'] + rng.uniform(-1, 1),
    ...             'b': rng.uniform(0, 10)}
    >>> fitter = FittingWithRestarts(TRF(), perturb=starts, seed=42)
    """

    covariance = property(_fitter_covariance)
    stdevs = property(_fitter_stdevs)
    std = property(_fitter_stdevs)

    def __init__(self, fitter, *, perturb, nrestart=4, center='initial',
                 seed=None, history=False):
        if not callable(getattr(fitter, '_fit_problem', None)):
            raise TypeError('fitter must support Prism prepared-problem fitting.')
        if not callable(perturb) and not isinstance(perturb, Mapping):
            raise TypeError('perturb must be a width mapping or a callable.')
        if isinstance(nrestart, (bool, np.bool_)) or not isinstance(nrestart, (int, np.integer)) or nrestart < 0:
            raise ValueError('nrestart must be a nonnegative integer.')
        if center not in ('initial', 'best'):
            raise ValueError("center must be 'initial' or 'best'.")
        if seed is not None and (isinstance(seed, (bool, np.bool_)) or
                not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError('seed must be a nonnegative integer or None.')
        self._fitter = fitter
        self.perturb = perturb if callable(perturb) else dict(perturb)
        self.nrestart = int(nrestart)
        self.center = center
        self.seed = None if seed is None else int(seed)
        self.history = bool(history)

    @property
    def _estimate_covariance(self):
        return self._fitter._estimate_covariance

    @property
    def max_evaluations(self):
        return self._fitter.max_evaluations

    @max_evaluations.setter
    def max_evaluations(self, value):
        self._fitter.max_evaluations = value

    @property
    def verbose(self):
        return self._fitter.verbose

    @verbose.setter
    def verbose(self, value):
        self._fitter.verbose = value

    def _multifit_spawn_fitter(self):
        worker = super()._multifit_spawn_fitter()
        worker._fitter = self._fitter._multifit_spawn_fitter()
        return worker

    @staticmethod
    def _parameter_name(model, name):
        """Resolve a full parameter name or an existing unambiguous model alias."""
        if name in model.param_names:
            return name
        try:
            parameter = getattr(model, name)
        except AttributeError:
            raise KeyError(f"Unknown perturbation parameter {name!r}.") from None
        for canonical in model.param_names:
            if getattr(model, canonical) is parameter:
                return canonical
        raise KeyError(f"Unknown perturbation parameter {name!r}.")

    def _widths(self, model):
        """Validate named widths once per recipe, before attempting any fit."""
        if callable(self.perturb):
            return None
        widths = {}
        for name, width in self.perturb.items():
            name = self._parameter_name(model, name)
            if name in widths:
                raise ValueError(f"Duplicate perturbation parameter {name!r}.")
            parameter = getattr(model, name)
            if parameter.fixed or parameter.tied:
                raise ValueError(f"Perturbation parameter {name!r} must be free.")
            if hasattr(width, 'unit'):
                raise TypeError('Perturbation widths require native numeric units.')
            width = np.broadcast_to(np.asarray(width, dtype=float), np.shape(parameter.value))
            if np.any(~np.isfinite(width)) or np.any(width < 0):
                raise ValueError(f"Perturbation width for {name!r} must be finite and nonnegative.")
            widths[name] = width.reshape(-1)
        return widths

    def _validate_fit_constraints(self, model, **kwargs):
        super()._validate_fit_constraints(model, **kwargs)
        self._widths(model)

    def _fit_single(self, model, x, y=None, z=None, weights=None, yerr=None,
                    statistic='chi2', inplace=False, **kwargs):
        self.fit_info = {}
        model, x, y, yerr, weights, mask = _resolve_fit_inputs(
            model, x, y, z, yerr, weights, kwargs.pop('mask', None))
        _validate_spectral_inputs(model, x, y, z, yerr, weights, statistic=statistic)
        x, y, yerr, weights, valid = _prepare_fit_data(
            x, y, yerr, weights, mask,
            filter_non_finite=kwargs.pop('filter_non_finite', False))
        self._fit_mask = valid
        if weights is None and yerr is not None:
            weights = np.zeros_like(yerr, dtype=float)
            np.divide(1., yerr, out=weights, where=valid)
        model = model if inplace else model.copy()
        problem = _FitProblem(model, x, y, weights, valid)
        return self._fit_problem(
            problem, statistic=statistic, weighted=weights is not None, **kwargs)

    def _start(self, problem, reference, rng, bounds, widths, positions):
        """Draw a free vector while retaining the complete linked graph."""
        parameters = problem.parameters
        values = reference[parameters.free].copy()
        if widths is not None:
            for name, width in widths.items():
                slots = positions[name]
                lower = np.maximum(bounds[slots, 0], values[slots] - width / 2)
                upper = np.minimum(bounds[slots, 1], values[slots] + width / 2)
                values[slots] = rng.uniform(lower, upper)
            return values

        center = {}
        for name in positions:
            raw = reference[parameters.slices[name]].copy()
            shape = np.shape(getattr(problem.model, name).value)
            if shape:
                raw = raw.reshape(shape)
                raw.setflags(write=False)
                center[name] = raw
            else:
                center[name] = float(raw[0])
        proposed = self.perturb(MappingProxyType(center), rng)
        if not isinstance(proposed, Mapping):
            raise TypeError('perturb(center, rng) must return a mapping.')
        seen = set()
        for name, value in proposed.items():
            try:
                name = self._parameter_name(problem.model, name)
            except KeyError:
                raise ValueError(f"Custom start parameter {name!r} must name a free parameter.") from None
            if name in seen:
                raise ValueError(f"Duplicate custom start parameter {name!r}.")
            seen.add(name)
            if name not in positions:
                raise ValueError(f"Custom start parameter {name!r} must name a free parameter.")
            if hasattr(value, 'unit'):
                raise TypeError('Custom starts require native numeric units.')
            shape = np.shape(getattr(problem.model, name).value)
            values[positions[name]] = np.broadcast_to(np.asarray(value, dtype=float), shape).reshape(-1)
        if np.any(~np.isfinite(values)) or np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1]):
            raise ValueError('Custom start values must be finite and within effective bounds.')
        return values

    def _fit_problem(self, problem, *, statistic='chi2', weighted=False, **kwargs):
        self.fit_info = {}
        parameters = problem.parameters
        widths = self._widths(problem.model)
        bounds = _box_bounds(problem.model, parameters)
        initial = problem.model.parameters.copy()
        positions = {}
        for name, section in parameters.slices.items():
            slots = np.flatnonzero((parameters.free >= section.start) & (parameters.free < section.stop))
            if slots.size:
                positions[name] = slots

        target = getattr(self, '_multifit_target', None)
        key = (1, *target.encode('utf-8')) if isinstance(target, str) else (0 if target is None else int(target),)
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=key))
        history = None
        if self.history:
            history = {
                name: np.full(self.nrestart + 1, np.nan)
                for name in ('cost', 'stat', 'nfev', 'improvement')
            }
            history.update(success=np.zeros(self.nrestart + 1, dtype=bool),
                           selected=np.zeros(self.nrestart + 1, dtype=bool))
        best_values = best_info = None
        total_nfev = 0
        evaluations_known = True
        error = None
        for trial in range(self.nrestart + 1):
            reference = initial
            if self.center == 'best' and best_info is not None and best_info.get('success', False):
                reference = best_values
            start = initial[parameters.free].copy() if trial == 0 else self._start(
                problem, reference, rng, bounds, widths, positions)
            parameters.values = start
            problem.update(start)
            self._fitter.fit_info = {}
            try:
                fitted = self._fitter._fit_problem(
                    problem, statistic=statistic, weighted=weighted, **kwargs)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exception:
                error = exception
                fitted = None
            info = self._fitter.fit_info
            nfev = info.get('nfev')
            if nfev is None or not np.isfinite(nfev):
                evaluations_known = False
            else:
                total_nfev += nfev
            cost = info.get('cost', np.nan)
            success = fitted is not None and bool(info.get('success', False))
            finite = fitted is not None and np.isfinite(cost) and np.all(np.isfinite(fitted.parameters))
            selected = finite and (best_info is None or
                (success and not best_info.get('success', False)) or
                (success == bool(best_info.get('success', False)) and cost < best_info['cost']))
            if history is not None:
                history['cost'][trial] = cost
                history['stat'][trial] = info.get('stat', np.nan)
                history['success'][trial] = success
                history['nfev'][trial] = np.nan if nfev is None else nfev
                history['selected'][trial] = selected
                if best_info is not None and np.isfinite(cost):
                    history['improvement'][trial] = best_info['cost'] - cost
            if selected:
                best_values = fitted.parameters.copy()
                best_info = info.copy()
                if info.get('param_cov') is not None:
                    best_info['param_cov'] = info['param_cov'].copy()

        if best_info is None:
            self.fit_info = dict(
                success=False, cost=np.nan, stat=np.nan,
                nfev=total_nfev if evaluations_known else None,
                message=str(error) if error is not None else 'No finite fit.',
            )
            if history is not None:
                self.fit_info['restarts'] = history
            if error is not None:
                raise error
            raise RuntimeError('No restart produced a finite fit.')
        best_info['nfev'] = total_nfev if evaluations_known else None
        if history is not None:
            best_info['restarts'] = history
        self.fit_info = best_info
        self._fitter.fit_info = best_info.copy()
        parameters.values = best_values[parameters.free].copy()
        fitted = problem.finish(parameters.values)
        return _attach_covariance(fitted, best_info.get('param_cov'))
