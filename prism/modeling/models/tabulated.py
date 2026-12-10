"""Spectra tabulated on a grid of physical parameters, interpolated between nodes.

A table holds one spectrum S_n(x) per node n of a regular grid of parameters
(p_1, ..., p_d), for example ionization parameter, turbulent velocity and column
density of a photoionization model. Between nodes the spectrum is multilinear in
the cell fractions

    t_i = (p_i - a_i)/(b_i - a_i)           on linear axes,
    t_i = ln(p_i/a_i)/ln(b_i/a_i)           on logarithmic axes,

where a_i < b_i are the nodes bracketing p_i:

    I(p, x) = sum over the 2^d cell corners c of  prod_i [t_i or (1 - t_i)] S_c(x).

This is the interpolation of XSPEC table models (OGIP METHOD 0 and 1). The
component is

    f = norm * I                  (transform=None)
    f = norm * exp(-I)            (transform='exp', I an optical depth)

with norm omitted for multiplicative tables. Inside a cell the derivative is
exact: dI/dp_i = sum_c prod_{j != i} [t_j or (1 - t_j)] (+-1) S_c * dt_i/dp_i.
"""
import copy
import itertools
import re

import numpy as np
from astropy.io import fits

from ..component import Component, _Function
from ..composition import Model
from .empirical import _numeric_array

__all__ = ['Tabulated']


class _Grid(_Function):
    def __init__(self, x, spectra, axes, log, norm, transform, name, start):
        self._x = _numeric_array(x, 'x').copy()
        self._spectra = _numeric_array(spectra, 'spectra').copy()
        if (self._x.ndim != 1 or self._x.size < 2 or not np.isfinite(self._x).all()
                or not np.all(np.diff(self._x) > 0)):
            raise ValueError('Table x must be finite and increasing, with at least two coordinates.')
        if not axes:
            raise ValueError('Provide at least one parameter axis.')
        self._names = tuple(axes)
        self._axes = tuple(_numeric_array(axes[key], key).copy() for key in self._names)
        shape = tuple(axis.size for axis in self._axes)+(self._x.size,)
        if self._spectra.shape != shape:
            raise ValueError(f'spectra must have shape {shape}: (*axes, len(x)).')
        if not np.isfinite(self._spectra).all():
            raise ValueError('Tabulated spectra must be finite.')
        self._log = tuple(key in log for key in self._names)
        unknown = set(log)-set(self._names)
        if unknown:
            raise ValueError(f'Logarithmic axes not in the table: {sorted(unknown)}.')
        for key, axis, logarithmic in zip(self._names, self._axes, self._log):
            if not key.isidentifier() or key == 'norm':
                raise ValueError(f'Axis name {key!r} must be an identifier other than "norm".')
            if axis.ndim != 1 or axis.size < 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError(f'Axis {key!r} must be finite and strictly increasing.')
            if logarithmic and axis[0] <= 0:
                raise ValueError(f'Logarithmic axis {key!r} must be positive.')
        if transform not in (None, 'exp'):
            raise ValueError("transform must be None or 'exp'.")
        self._transform = transform
        self._norm = norm is not None
        for array in (self._x, self._spectra, *self._axes):
            array.setflags(write=False)

        # Parameters start at the axis midpoint unless given; norm, if present, is last.
        parameters = {key: float(axis[axis.size//2]) for key, axis in zip(self._names, self._axes)}
        unknown = set(start)-set(parameters)
        if unknown:
            raise TypeError(f'Unknown table parameters: {sorted(unknown)}.')
        parameters.update(start)
        if self._norm:
            parameters['norm'] = norm
        self._init_parameters(parameters, name)
        for key, axis in zip(self._names, self._axes):
            parameter = getattr(self, key)
            parameter.bounds = (float(axis[0]), float(axis[-1]))   # no extrapolation
            if axis.size == 1:
                parameter.fixed = True
        if self._norm:
            self.norm.bounds = (0., None)
        self.linear_params = ('norm',) if self._norm else ()
        self._derivative = self._jacobian
        self.fit_deriv = self._jacobian
        self._grid = None
        self._sampled = None

    # -- tabulated spectra at the requested x ----------------------------------

    def _sample(self, x):
        """Every node spectrum at x, shape (*axes, len(x)); zero outside the table."""
        x = _numeric_array(x, 'x')
        rows = self._spectra.reshape(-1, self._x.size)
        right = np.clip(np.searchsorted(self._x, x), 1, self._x.size-1)
        left = right-1
        u = (x-self._x[left])/(self._x[right]-self._x[left])
        sampled = rows[:, left]*(1-u)+rows[:, right]*u
        sampled[:, (x < self._x[0]) | (x > self._x[-1])] = 0.
        return sampled.reshape(self._spectra.shape[:-1]+(x.size,))

    def _prepare_grid(self, x):
        # Fits evaluate on one grid: interpolate the whole table in x once.
        prepared = copy.copy(self)
        prepared._grid = x
        prepared._sampled = self._sample(x)
        prepared._sampled.setflags(write=False)
        prepared._derivative = prepared._jacobian
        prepared.fit_deriv = prepared._jacobian
        return prepared

    def _table(self, x):
        if self._sampled is not None and x is self._grid:
            return self._sampled
        return self._sample(x)

    # -- multilinear interpolation over the parameter cell ---------------------

    def _cell(self, values):
        """Lower node, fraction t and dt/dp on every axis."""
        cells = []
        for key, axis, logarithmic, p in zip(self._names, self._axes, self._log, values):
            tolerance = 1e-9*max(1., abs(axis[0]), abs(axis[-1]))
            if not axis[0]-tolerance <= p <= axis[-1]+tolerance:
                raise ValueError(f'{key}={p:g} is outside the table range [{axis[0]:g}, {axis[-1]:g}].')
            if axis.size == 1:
                cells.append((0, 0., 0.))
                continue
            p = min(max(p, axis[0]), axis[-1])
            low = min(np.searchsorted(axis, p, side='right')-1, axis.size-2)
            a, b = axis[low], axis[low+1]
            if logarithmic:
                t, dt = np.log(p/a)/np.log(b/a), 1/(p*np.log(b/a))
            else:
                t, dt = (p-a)/(b-a), 1/(b-a)
            cells.append((low, t, dt))
        return cells

    def _interpolate(self, table, values, derivatives):
        """I and, if requested, dI/dp_i from the 2^d corners of the cell."""
        cells = self._cell(values)
        steps = [(0,) if axis.size == 1 else (0, 1) for axis in self._axes]
        total = 0.
        gradient = [0. for _ in cells] if derivatives else None
        for corner in itertools.product(*steps):
            spectrum = table[tuple(low+k for (low, _, _), k in zip(cells, corner))]
            factors = [t if k else 1-t for (_, t, _), k in zip(cells, corner)]
            total = total+np.prod(factors)*spectrum
            if derivatives:
                for i, ((_, _, dt), k) in enumerate(zip(cells, corner)):
                    if self._axes[i].size == 1:
                        continue
                    others = np.prod(factors[:i]+factors[i+1:])
                    gradient[i] = gradient[i]+others*(dt if k else -dt)*spectrum
        return total, gradient

    def evaluate(self, x, *parameters):
        values = parameters[:len(self._names)]
        norm = parameters[-1] if self._norm else 1.
        intensity, _ = self._interpolate(self._table(x), values, derivatives=False)
        shape = np.exp(-intensity) if self._transform == 'exp' else intensity
        return norm*shape

    def _jacobian(self, x, *parameters):
        values = parameters[:len(self._names)]
        norm = parameters[-1] if self._norm else 1.
        table = self._table(x)
        intensity, gradient = self._interpolate(table, values, derivatives=True)
        size = table.shape[-1]
        if self._transform == 'exp':
            shape = np.exp(-intensity)
            rows = [-norm*shape*np.broadcast_to(g, (size,)) for g in gradient]
        else:
            shape = intensity
            rows = [norm*np.broadcast_to(g, (size,)) for g in gradient]
        if self._norm:
            rows.append(np.broadcast_to(shape, (size,)))
        return np.array(rows, dtype=float)


class Tabulated(Component):
    """Spectrum interpolated on a grid of tabulated models.

    Interpolates spectra computed on a regular grid of physical parameters,
    such as photoionization or stellar-population models, as XSPEC table
    models do. Each axis becomes a continuous, non-linear parameter bounded by
    the axis range; the optional ``norm`` scales the spectrum and is linear.

    Parameters
    ----------
    x : array_like
        Finite increasing coordinates of the tabulated spectra, in the numeric
        units of the model coordinate.
    spectra : array_like
        Spectra with shape ``(*axes, len(x))``: one spectrum per grid node.
    axes : dict
        Ordered mapping from parameter name to its finite increasing node
        values, one entry per leading axis of ``spectra``. A single node gives
        a fixed parameter.
    log : iterable of str, optional
        Axes interpolated in the logarithm of the parameter (OGIP METHOD 1).
    norm : float or None, optional
        Initial normalization, default 1. None gives a table without
        normalization, for multiplicative use (``source * table``).
    transform : {None, 'exp'}, optional
        'exp' returns ``norm * exp(-I)``, with I an interpolated optical depth,
        as XSPEC exponential tables.
    name : str, optional
        Component label, default 'table'.
    **start
        Initial parameter values; omitted axes start at their middle node.

    Notes
    -----
    Spectra are interpolated linearly in x, as sampled values, and are zero
    outside the tabulated range; parameters are never extrapolated. Between
    nodes the interpolation is multilinear in the cell fractions defined in
    the module documentation, and the Jacobian is analytic. At a node the
    derivative is one-sided, taken from the next cell.
    """
    def __init__(self, x, spectra, axes, log=(), norm=1., transform=None, name='table', **start):
        leaf = _Grid(x, spectra, dict(axes), tuple(log), norm, transform, name, start)
        leaf._model_class = type(self)
        Model.__init__(self, component=leaf)

    @property
    def axes(self):
        """Parameter axes as a dict of node values."""
        return dict(zip(self.component._names, self.component._axes))

    @classmethod
    def from_ogip(cls, filename, transform=None, name=None):
        """Read an OGIP table model (the XSPEC atable/mtable/etable format).

        Parameters
        ----------
        filename : str or path
            OGIP FITS table with PARAMETERS, ENERGIES and SPECTRA extensions.
        transform : {None, 'exp'}, optional
            'exp' for an exponential table (XSPEC ``etable``): the tabulated
            values are optical depths. The file does not record this choice.
        name : str, optional
            Component label; default the table's MODLNAME.

        Returns
        -------
        Tabulated
            On x = energy-bin centres in keV. Additive tables (ADDMODEL = T)
            have ``norm`` and are converted from photons per bin to density
            per keV, dividing by the bin width; other tables have no ``norm``.

        Notes
        -----
        Parameter names are lowercased, with characters other than letters,
        digits and underscores replaced by underscores. Initial values and
        frozen parameters (negative DELTA) follow the file. The table redshift
        option is not applied: compose with ``Redshift(z, axis='energy')``.
        Additional-parameter spectra and energy-filtered tables raise errors.
        """
        x, spectra, axes, log, start, frozen, additive, label = _read_ogip(filename)
        model = cls(x, spectra, axes, log=log, norm=1. if additive else None,
                    transform=transform, name=name or label, **start)
        for key in frozen:
            getattr(model.component, key).fixed = True
        return model

    from_xspec = from_ogip


def _read_ogip(filename):
    """Arrays of an OGIP table model, following OGIP Memo 92-009."""
    with fits.open(filename) as hdul:
        names = [hdu.name for hdu in hdul]
        for required in ('PARAMETERS', 'ENERGIES', 'SPECTRA'):
            if required not in names:
                raise ValueError(f'{filename} lacks the {required} extension of an OGIP table model.')
        primary = hdul[0].header
        parameters = hdul['PARAMETERS']
        energies = hdul['ENERGIES'].data
        spectra = hdul['SPECTRA'].data
        if int(parameters.header.get('NADDPARM', 0)) != 0:
            raise NotImplementedError('Additional-parameter spectra are not supported.')
        if int(primary.get('NXFLTEXP', 0)) != 0:
            raise NotImplementedError('Energy-filtered tables are not supported.')
        additive = bool(primary.get('ADDMODEL', False))
        label = str(primary.get('MODLNAME', 'table')).strip() or 'table'

        axes, log, start, frozen = {}, [], {}, []
        for row in parameters.data:
            key = re.sub(r'\W', '_', str(row['NAME']).strip().lower())
            if key[0].isdigit():
                key = '_'+key
            if key in axes:
                raise ValueError(f'Parameter names collide after sanitizing: {key!r}.')
            method = int(row['METHOD'])
            if method not in (0, 1):
                raise ValueError(f'Unsupported interpolation METHOD {method} for {key!r}.')
            axes[key] = np.asarray(row['VALUE'], dtype=float)[:int(row['NUMBVALS'])]
            if method == 1:
                log.append(key)
            start[key] = float(row['INITIAL'])
            if float(row['DELTA']) < 0:
                frozen.append(key)

        lo = np.asarray(energies['ENERG_LO'], dtype=float)
        hi = np.asarray(energies['ENERG_HI'], dtype=float)
        values = np.asarray(spectra['INTPSPEC'], dtype=float).reshape(len(spectra), -1)
        nodes = np.asarray(spectra['PARAMVAL'], dtype=float).reshape(len(spectra), -1)

    # Place each record by its parameter values rather than assuming an order.
    shape = tuple(axis.size for axis in axes.values())
    if values.shape != (int(np.prod(shape)), lo.size) or nodes.shape[1] != len(axes):
        raise ValueError('SPECTRA does not match the parameter grid and energy bins.')
    table = np.full(shape+(lo.size,), np.nan)
    for record, point in zip(values, nodes):
        index = []
        for axis, p in zip(axes.values(), point):
            match = np.flatnonzero(np.isclose(axis, p, rtol=1e-6, atol=0.))
            if match.size != 1:
                raise ValueError(f'Record parameter {p:g} is not a node of its axis.')
            index.append(int(match[0]))
        table[tuple(index)] = record
    if np.isnan(table).any():
        raise ValueError('SPECTRA does not cover every grid node exactly once.')

    x = 0.5*(lo+hi)
    if additive:
        table = table/(hi-lo)   # photons per bin -> photons per keV at the bin centre
    return x, table, axes, log, start, frozen, additive, label
