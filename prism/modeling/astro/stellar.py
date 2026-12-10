"""Stellar population grids, their spectral model and the analysis of fitted weights.

A simple stellar population (SSP) is the spectrum S_k(lambda) of stars formed in
one burst, with age and metallicity k, per solar mass formed. A galaxy spectrum
is modelled as a non-negative mixture broadened by the line-of-sight velocity
distribution (LOSVD):

    f(lambda) = sum_k w_k [LOSVD * S_k](lambda),

so each weight w_k is the mass formed in population k, in the flux units of
the data divided by those of the spectra. Light, present-day mass, mean ages
and metallicities, mass-to-light ratios and star formation histories follow
from the weights and the grid (Cappellari 2023, Sect. 4).
"""

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ..models.empirical import Templates
from .kinematics import LOSVD

__all__ = ['SSPGrid', 'StellarPopulations', 'ssp']


class SSPGrid:
    """Spectra of simple stellar populations on a grid of population parameters.

    Parameters
    ----------
    wave : array_like
        Increasing rest-frame wavelengths of the spectra, shape (n_wave,).
    spectra : array_like
        Spectra with shape (*grid, n_wave): one spectrum per grid point,
        flux density per unit wavelength per solar mass formed.
    axes : dict
        Ordered grid axes, name -> increasing values, one per leading axis of
        ``spectra``. Prism's conventions are ``age`` in Gyr and ``metal`` as
        [M/H] in dex.
    mass : array_like, optional
        Present-day stellar mass, living stars and remnants, per solar mass
        formed, with the grid shape.
    fwhm : float or array_like, optional
        Spectral resolution of the spectra, FWHM in wavelength units, scalar
        or per wavelength.

    Notes
    -----
    The grid only stores and selects the library; ``ssp`` builds the
    spectral model and ``StellarPopulations`` analyses fitted weights.
    """

    def __init__(self, wave, spectra, axes, mass=None, fwhm=None):
        self.wave = np.asarray(wave, dtype=float)
        self.spectra = np.asarray(spectra, dtype=float)
        self.axes = {name: np.asarray(values, dtype=float) for name, values in axes.items()}
        if self.wave.ndim != 1 or not np.all(np.diff(self.wave) > 0):
            raise ValueError('wave must be one-dimensional and increasing.')
        if self.spectra.shape != (*self.shape, self.wave.size):
            raise ValueError(f'spectra must have shape (*grid, n_wave) = {(*self.shape, self.wave.size)}; '
                             f'got {self.spectra.shape}.')
        self.mass = None if mass is None else np.asarray(mass, dtype=float)
        if self.mass is not None and self.mass.shape != self.shape:
            raise ValueError(f'mass must have the grid shape {self.shape}.')
        self.fwhm = None if fwhm is None else np.asarray(fwhm, dtype=float)

    @property
    def shape(self):
        """Grid shape, one entry per axis."""
        return tuple(values.size for values in self.axes.values())

    @classmethod
    def from_ppxf(cls, filename):
        """Read an SPS library in pPXF's ``.npz`` format.

        The file stores ``templates`` (n_wave, n_age, n_metal) per solar mass
        formed, ``lam`` in Angstrom, ``ages`` in Gyr, ``metals`` as [M/H],
        ``masses`` (present-day stellar mass per mass formed) and ``fwhm``.
        Wavelengths are kept as stored by pPXF.
        """
        with np.load(Path(filename)) as data:
            return cls(wave=data['lam'], spectra=np.moveaxis(data['templates'], 0, -1),
                       axes={'age': data['ages'], 'metal': data['metals']},
                       mass=data['masses'], fwhm=data['fwhm'])

    def select(self, wave=None, **ranges):
        """Sub-grid within closed ranges, e.g. ``select(wave=(4500, 6000), age=(0.1, 14))``."""
        unknown = set(ranges) - set(self.axes)
        if unknown:
            raise ValueError(f'Unknown axes {sorted(unknown)}; available: {list(self.axes)}.')
        keep = {name: np.ones(values.size, dtype=bool) for name, values in self.axes.items()}
        for name, (lower, upper) in ranges.items():
            keep[name] = (self.axes[name] >= lower) & (self.axes[name] <= upper)
        pixels = np.ones(self.wave.size, dtype=bool)
        if wave is not None:
            pixels = (self.wave >= wave[0]) & (self.wave <= wave[1])
        index = np.ix_(*keep.values())
        fwhm = self.fwhm if self.fwhm is None or self.fwhm.ndim == 0 else self.fwhm[pixels]
        return SSPGrid(wave=self.wave[pixels], spectra=self.spectra[index][..., pixels],
                       axes={name: values[keep[name]] for name, values in self.axes.items()},
                       mass=None if self.mass is None else self.mass[index], fwhm=fwhm)

    def __repr__(self):
        axes = ', '.join(f'{name}: {values.size} in [{values[0]:.4g}, {values[-1]:.4g}]'
                         for name, values in self.axes.items())
        return f'SSPGrid({axes}; {self.wave.size} wavelengths in [{self.wave[0]:.1f}, {self.wave[-1]:.1f}])'


def ssp(grid, redshift=0., moments=2, name='ssp', **losvd):
    """Model a galaxy spectrum as SSP spectra broadened by a LOSVD.

    Returns ``Templates(grid.wave, grid.spectra) | LOSVD(...)``: weights
    w0, w1, ... in the C order of the grid (``model[name].weights`` restores
    the grid shape) and the kinematics offset, sigma (km/s) and h3 ... with
    ``moments > 2``. The LOSVD applies the systemic redshift with flux
    conservation, so the model is evaluated at observed wavelengths.

    Parameters
    ----------
    grid : SSPGrid
        Library; restrict it with ``grid.select`` to what the data can
        constrain, as fewer spectra fit faster.
    redshift : float, optional
        Systemic redshift, fixed. Default 0.
    moments : int, optional
        Gauss-Hermite moments of the LOSVD. Default 2.
    name : str, optional
        Name of the template component. Default 'ssp'.
    **losvd
        Further LOSVD options: offset, sigma, h3, ..., oversample, name.

    Notes
    -----
    Instrumental resolution belongs to the dataset response. The spectra
    already carry the library resolution ``grid.fwhm``, which the observed
    frame stretches by (1 + z): the response should broaden by the
    difference in quadrature, FWHM_inst**2 - ((1 + z) FWHM_lib)**2, and the
    library must resolve better than the instrument. Multiplicative or
    additive continua compose with the result, e.g. ``spline*ssp(grid)``
    with one spline coefficient fixed to keep the products linear.
    """
    templates = Templates(grid.wave, grid.spectra, name=name)
    return templates | LOSVD(redshift=redshift, moments=moments, **losvd)


class StellarPopulations:
    """Physical summaries of weights on a stellar population grid.

    Parameters
    ----------
    grid : SSPGrid
        Library used in the fit.
    weights : array_like
        Mass formed per population, shape (..., *grid.shape): for example
        ``model['ssp'].weights``, maps (ny, nx, *grid.shape) from a cube or
        samples of either. Units are those of the fitted weights.
    window : tuple of float, optional
        Rest-frame wavelength range whose mean flux density defines light.
        Required for light-weighted quantities.

    Notes
    -----
    Leading axes broadcast through every quantity. Means follow pPXF
    (Cappellari 2023, eq. 39): ``mean('age', log=True)`` is the weighted
    <log10(age/Gyr)>. Uncertainties follow by evaluating the same quantities
    on bootstrap or Monte Carlo weights; the covariance of non-negative
    weights at their bounds does not describe them.
    """

    def __init__(self, grid, weights, window=None):
        self.grid = grid
        self.formed = np.asarray(weights, dtype=float)
        if self.formed.shape[self.formed.ndim - len(grid.shape):] != grid.shape:
            raise ValueError(f'weights must end with the grid shape {grid.shape}; got {self.formed.shape}.')
        self.window = window
        self._grid_axes = tuple(range(-len(grid.shape), 0))

    @property
    def mass(self):
        """Present-day stellar mass per population, living stars and remnants."""
        if self.grid.mass is None:
            raise ValueError('The grid has no present-day mass per mass formed.')
        return self.formed*self.grid.mass

    @property
    def light(self):
        """Mean flux density per population in ``window``."""
        if self.window is None:
            raise ValueError('Set window=(min, max) to define light.')
        pixels = (self.grid.wave >= self.window[0]) & (self.grid.wave <= self.window[1])
        if not pixels.any():
            raise ValueError('The light window contains no wavelengths of the grid.')
        return self.formed*self.grid.spectra[..., pixels].mean(axis=-1)

    def mean(self, axis, weighting='mass', log=False):
        """Weighted mean of a grid axis.

        Parameters
        ----------
        axis : str
            Grid axis, such as 'age' or 'metal'.
        weighting : {'mass', 'light'}, optional
            'mass' weights by mass formed, as the fitted weights; 'light' by
            the flux in ``window``. Default 'mass'.
        log : bool, optional
            Average log10 of the axis values, as for ages. Default False.
        """
        values = self.grid.axes[axis]
        values = np.log10(values) if log else values
        shape = [1]*len(self.grid.shape)
        shape[list(self.grid.axes).index(axis)] = values.size
        if weighting == 'mass':
            weights = self.formed
        elif weighting == 'light':
            weights = self.light
        else:
            raise ValueError("weighting must be 'mass' or 'light'.")
        return np.sum(weights*values.reshape(shape), axis=self._grid_axes)/np.sum(weights, axis=self._grid_axes)

    def mass_to_light(self):
        """Present-day stellar mass over mean flux density in ``window``."""
        return np.sum(self.mass, axis=self._grid_axes)/np.sum(self.light, axis=self._grid_axes)

    def sfh(self):
        """Star formation history: mass formed per year in age bins.

        Returns
        -------
        edges : ndarray
            Age bin edges in Gyr, midpoints in log age between grid ages and
            half a step beyond the ends.
        rate : ndarray
            Mass formed per year in each bin, summed over the other axes,
            shape (..., n_age), in weight units per year.
        """
        ages = self.grid.axes['age']
        log_age = np.log10(ages)
        middle = 0.5*(log_age[1:] + log_age[:-1])
        edges = 10**np.r_[2*log_age[0] - middle[0], middle, 2*log_age[-1] - middle[-1]]
        position = list(self.grid.axes).index('age')
        others = tuple(axis for k, axis in enumerate(self._grid_axes) if k != position)
        formed = np.sum(self.formed, axis=others) if others else self.formed
        return edges, formed/(np.diff(edges)*1e9)

    def save(self, filename, overwrite=False):
        """Write weights, grid and summary maps to a FITS file.

        Extensions: FORMED, the weights with FITS axes reversed; GRID, one row
        per population with its axis values and, when available, present-day
        mass and light per mass formed; MASS, the total present-day mass;
        <AXIS>_MW and, with a window, <AXIS>_LW for every axis (LOGAGE for
        age, in log10(age/yr)) and ML, the mass-to-light ratio.
        """
        header = fits.Header()
        header['WEIGHTS'] = ('mass formed', 'FORMED: weights per population')
        if self.window is not None:
            header['LWMIN'], header['LWMAX'] = self.window[0], self.window[1]
        def image(data, name):
            return fits.ImageHDU(np.atleast_1d(data), name=name)    # one spectrum gives 1-element maps

        hdus = [fits.PrimaryHDU(header=header), image(self.formed, 'FORMED')]

        columns = {name.upper(): values for name, values in
                   zip(self.grid.axes, np.meshgrid(*self.grid.axes.values(), indexing='ij'))}
        if self.grid.mass is not None:
            columns['MASS_PER_FORMED'] = self.grid.mass
        if self.window is not None:
            pixels = (self.grid.wave >= self.window[0]) & (self.grid.wave <= self.window[1])
            columns['LIGHT_PER_FORMED'] = self.grid.spectra[..., pixels].mean(axis=-1)
        hdus.append(fits.BinTableHDU(Table({key: value.ravel() for key, value in columns.items()}),
                                     name='GRID'))

        if self.grid.mass is not None:
            hdus.append(image(np.sum(self.mass, axis=self._grid_axes), 'MASS'))
        weightings = ['mass'] + (['light'] if self.window is not None else [])
        for axis in self.grid.axes:
            for weighting in weightings:
                suffix = {'mass': 'MW', 'light': 'LW'}[weighting]
                if axis == 'age':
                    data, label = self.mean(axis, weighting, log=True) + 9, f'LOGAGE_{suffix}'
                else:
                    data, label = self.mean(axis, weighting), f'{axis.upper()}_{suffix}'
                hdus.append(image(data, label))
        if self.grid.mass is not None and self.window is not None:
            hdus.append(image(self.mass_to_light(), 'ML'))
        fits.HDUList(hdus).writeto(filename, overwrite=overwrite)
