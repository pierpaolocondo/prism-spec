"""Numerical single/joint fits, rejection, uncertainties and independent batches.

SciPy, Sherpa and VarPro use Prism's common numerical problem. Astropy fitter adapters
are available in modeling.interop.astropy; experimental solvers in prism.experimental.
"""
from . import utils, scipyfit, sherpafit, varpro, penalties, outremoval, restarts, multifit, uncertainty
from .utils import apply_tied
from .data import Dataset
from .results import FitResult
from .scipyfit import *
from .varpro import *
from .penalties import *
from .sherpafit import *
from .multifit import *
from .outremoval import *
from .restarts import *

__all__ = ['Dataset', 'FitResult', 'apply_tied', 'MultiFitResult', 'SpectrumFitResult', 'MultiFitParameter']
__all__ += scipyfit.__all__ + varpro.__all__ + penalties.__all__ + sherpafit.__all__ + outremoval.__all__ + restarts.__all__

from .extension import get_max_evaluations, set_max_evaluations
__all__ += ['get_max_evaluations', 'set_max_evaluations']
