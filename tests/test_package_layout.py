"""Stable imports keep development solvers and legacy adapters separate."""
import subprocess
import sys


def test_supported_import_does_not_load_experimental_solvers():
    code = """
import sys
from prism.modeling import fitting
assert 'prism.experimental' not in sys.modules
assert hasattr(fitting, 'SeparableTRF')
for name in ('LMFitter', 'TRFLSQFitter', 'SLSQPLSQFitter'):
    assert not hasattr(fitting, name), name
from prism.psf import ChromaticPSF, aperture, optimal
from prism.modeling.interop.astropy import TRFLSQFitter, SLSQPLSQFitter
from prism.experimental import LMFitter
from prism.modeling.astro.lines import LineSet, GaussianProfile
from prism.modeling.astro.lines.measurements import select_line, profile_metrics
assert 'prism.modeling.line_analysis' not in sys.modules
from prism.modeling import models
from importlib.util import find_spec
assert find_spec('prism.modeling.models.lines') is None
for name in ('GaussianLine', 'GaussianLines', 'LorentzianLine', 'VoigtLine'):
    assert not hasattr(models, name), name
assert not hasattr(models, 'nlr')
from prism.modeling import Model, astro
assert isinstance(astro.nlr(), Model)
assert isinstance(astro.blr(), Model)
assert find_spec('prism.modeling.lines') is None
from prism.modeling.fitting.multifit import MultiFitResult
from prism.modeling.fitting.multifit.results import MultiFitResult as Implementation
assert MultiFitResult is Implementation
"""
    subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True)
