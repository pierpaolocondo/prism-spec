"""
prism.modeling — general components, fitting, domain models and I/O.

Submodules
----------
models
    Generic tabulated and empirical components (templates, splines, grids).
operators
    Linear operators applied to source models (responses, convolutions).
astro
    Astrophysical components: lines and their measurements, kinematics,
    stellar populations and AGN presets.
fitting
    Single-spectrum and multi-spectrum fitting tools.
io
    FITS I/O for fitted models and multi-fit results.
"""
from .composition import Model
from .component import Component
from .metrics import Metric
from .components import get_components, ModelComponents
from .operators.response import Response
from .operators.convolution import Convolution
from .display import (
    get_model_expression,
    format_model_text,
    format_model_html,
    format_fit_text,
    format_fit_html,
    show_model,
)

# YAML hooks for native components, operators and supported Astropy models.
from . import serialization as _serialization
