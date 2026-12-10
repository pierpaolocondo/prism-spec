"""
prism.modeling.astro — astrophysical components and operators.

``lines``
    Line profiles, ``LineSet`` and ``GaussianLines``/``LorentzianLines``/
    ``VoigtLines``, transition tables, and post-fit selection and measurements
    (``select_line``, ``measure_line``, ...).
``kinematics``
    ``Shift`` and ``Redshift`` of a whole spectrum, and ``LOSVD`` broadening.
``stellar``
    ``SSPGrid`` libraries, the ``ssp`` preset and ``StellarPopulations``.
``agn``
    Line-set presets ``nlr``, ``blr``, ``fe``, ``fe_uv``, ``balmer`` and the
    ``BalmerContinuum``.

Every public name is available here, e.g.
``from prism.modeling.astro import GaussianLines, LOSVD, ssp``.
"""
from .lines import (
    GaussianProfile, LorentzianProfile, VoigtProfile, LineSet,
    GaussianLines, LorentzianLines, VoigtLines,
)
from .lines.measurements import (
    LineResult, MultiLineMeasurements, SelectedLineProfile, SelectedLineCollection,
    measure_line, profile_metrics, sample_line_measurements, select_line,
)
from .kinematics import LOSVD, Shift, Redshift
from .stellar import SSPGrid, StellarPopulations, ssp
from .agn import nlr, blr, fe, fe_uv, balmer, BalmerContinuum, BALMER_EDGE

__all__ = [
    'GaussianProfile', 'LorentzianProfile', 'VoigtProfile', 'LineSet',
    'GaussianLines', 'LorentzianLines', 'VoigtLines',
    'LineResult', 'MultiLineMeasurements', 'SelectedLineProfile', 'SelectedLineCollection',
    'measure_line', 'profile_metrics', 'sample_line_measurements', 'select_line',
    'LOSVD', 'Shift', 'Redshift',
    'SSPGrid', 'StellarPopulations', 'ssp',
    'nlr', 'blr', 'fe', 'fe_uv', 'balmer', 'BalmerContinuum', 'BALMER_EDGE',
]
