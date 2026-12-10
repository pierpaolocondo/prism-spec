"""
prism.modeling.models — generic tabulated and empirical components.

``FixedTemplate``
    Interpolated tabulated curve with no free parameters.
``Templates``
    Non-negative linear combination of tabulated spectra, weights w0, w1, ...
``BSpline``
    Native B-spline with scalar coefficients and a prepared sparse basis.
``Tabulated``
    Spectra on a grid of physical parameters, interpolated between nodes as
    XSPEC table models; ``Tabulated.from_ogip`` reads OGIP tables.

Astrophysical models (lines, kinematics, stellar populations, AGN) live in
``prism.modeling.astro``; Astropy models enter through ``Model.from_astropy``.
"""
from .empirical import *
from .tabulated import *
from .empirical import __all__ as _empirical
from .tabulated import __all__ as _tabulated

__all__ = [*_empirical, *_tabulated]
