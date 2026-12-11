![Prism header](docs/logo/header.svg)

# prism

**From simple regression to complex spectroscopic analysis.**

[![Paper](https://img.shields.io/badge/DOI-A%26A%20715%2C%20A240%20%282026%29-blue)](https://doi.org/10.1051/0004-6361/202660868)

**Prism is a Python toolbox for building, fitting, and exploring numerical
models.** From a simple regression to the analysis of thousands of spectra,
it provides a common framework for turning data into meaningful measurements.

Start with an ordinary Python function. Combine model components, connect
their parameters, introduce constraints, and fit them to individual or
multiple datasets. Carry the fitted model into further analysis, derive
measurements, and propagate their uncertainties.

Born out of astronomical research, Prism extends this general-purpose
framework with dedicated tools for spectroscopy and integral-field
observations, from spectral line modeling and instrumental responses to
spectral extraction, PSF calibration, and spatially resolved analysis.

> [!IMPORTANT]
> Prism is under active development, and several of its capabilities
> are part of ongoing research beyond those presented in
> [Condò et al. (2026)](https://doi.org/10.1051/0004-6361/202660868).
>
> If you are interested in using these newer tools for scientific
> research, please get in touch! Scientific discussions, feedback,
> and opportunities for collaboration are very welcome.

![Prism overview](docs/images/prism-overview.svg)

Built on over two years of research and development, Prism is designed
to make sophisticated modeling workflows accessible without sacrificing
flexibility or computational efficiency. Already used in
[published research](https://doi.org/10.1051/0004-6361/202660868),
it continues to evolve alongside new scientific applications.

## Installation

Prism requires **Python 3.11 or newer**.

```bash
git clone https://github.com/pierpaolocondo/prism-spec.git
cd prism-spec
python -m pip install .
```

For an editable installation, use `python -m pip install -e .` instead.

The distribution is called `prism-spec`, while the Python import name
is simply `prism`. Dependencies are installed automatically and listed
in [pyproject.toml](pyproject.toml).

## Quick start

### Your function, your model

Any ordinary Python function can become a fittable component.
Let's start with a simple linear regression:

```python
from prism.modeling import Component
from prism.modeling.fitting import TRF


def linear(x, slope, intercept):
    return slope * x + intercept


model = Component(
    function=linear,
    parameters={"slope": 1.0, "intercept": 0.0},
    name="linear",
)

result = TRF()(model=model, x=x, y=y, yerr=yerr)
```

Here `x`, `y`, and `yerr` are your coordinate, data, and uncertainty
arrays. The same interface works with nonlinear functions and more
complex models.

Parameters can be bounded, fixed, or linked to one another:

```python
model.slope.bounds = (0.0, None)
```

Add or multiply components to build richer models, or use joint fitting
to connect selected parameters across datasets with different sampling
and instrumental responses.

Existing Astropy models can also join in through `Model.from_astropy()`.

Explore [Custom Components](examples/Custom%20Components.ipynb)
to get started.

## Highlights

### Build once, connect what matters

Complex models often contain components that are not independent.
Parameters may share physical properties, follow known relationships,
or need to remain consistent across different observations.

Prism provides the building blocks to express these relationships directly
in the model, rather than rebuilding the fitting logic for every problem.

- Custom and composite models.
- Parameter bounds, fixed values, and links.
- Independent batch fitting and joint fitting.
- Covariance-based and bootstrap uncertainty estimation.
- Saving and reloading fit sessions.
- Interoperability with Astropy models.

The default SciPy trust-region fitter (`TRF`) works out of the box.
Install [Sherpa](https://sherpa.readthedocs.io/) separately to access
its optional robust optimizers.

For Astropy workflows, Prism also provides the `TRFLSQFitter` adapter
in `prism.modeling.interop.astropy`.

See the [fitting guide](prism/modeling/fitting/README.md) for more details.

### A line list becomes a model

Spectral modeling often means fitting many transitions at once.
Some share a velocity and width; others have known relative strengths.

Rather than defining each line independently, Prism lets a transition
table describe the line set, while shared parameters describe its
physical and kinematic properties.

Here is an oxygen doublet combined with an Astropy power-law continuum:

```python
from astropy import units as u
from astropy.modeling.models import PowerLaw1D
from prism.modeling import Model
from prism.modeling.lines import GaussianLines

transitions = {
    "name": ["OIII", "OIII"],
    "position": [4958.9, 5006.8] * u.AA,
    "weight": [1.0 / 2.98, 1.0],
}

narrow = GaussianLines(transitions, flux=3.0, fwhm=250.0, name="narrow")

continuum = Model.from_astropy(
    PowerLaw1D(amplitude=1.0, x_0=5000.0, alpha=1.0, fixed={"x_0": True})
)

model = continuum + narrow
```

Here `fwhm` is expressed in km/s, `flux` sets the reference transition's
integrated flux, and the weights define relative transition fluxes.

Gaussian, Lorentzian, and Voigt profiles are ready to use. Bring your
own profile with `LineSet`, load external transition tables, or start
from the bundled line lists.

Explore [Line Components](examples/Line%20Components.ipynb)
or the [line modeling guide](prism/modeling/lines/README.md).

### Keep the source and instrument separate

An observed spectrum is the source seen through an instrument.
Finite spectral resolution broadens features and blends nearby lines.

Prism lets you model the intrinsic source and instrumental response
separately, combining them only when comparing the model with the data.

```python
from prism.modeling.operators import InstrumentResponse, SpectralResponse

response = SpectralResponse(
    instrument=InstrumentResponse.from_fixed_fwhm(wave, 2.0),
    wave=wave,
)

observed_model = model | response
```

Here `wave` is a wavelength grid in Angstrom and the instrumental
FWHM is 2 Angstrom.

The response broadens the model, while the intrinsic profile remains
available for physical measurements. Different datasets can carry
different responses, even when sharing the same source model.

Explore
[Operators and Responses](examples/Operators%20and%20Responses.ipynb)
to work with instrumental responses and custom linear operators.

### The fit is just the beginning

Best-fit parameters are often not the quantities you actually need.

A spectral feature may contain several overlapping lines or kinematic
components. Its total flux, width, or velocity need not correspond
to any individual model parameter.

Prism lets you select the feature of interest, measure its properties,
and propagate correlated parameter uncertainties.

```python
from prism.modeling import select_line

result = TRF()(model=model, x=x, y=y, yerr=yerr)

line = select_line(
    result, "OIII", components="narrow", position=5006.8 * u.AA
)

measured = line.measure()

uncertainty = line.sample(
    n_samples=200, method="covariance", random_state=41
)

uncertainty.to_frame(metrics=["flux", "fwhm", "moment1"])
```

Measurements operate on intrinsic profiles, before instrumental responses.
Combine kinematic components, measure blended features and equivalent
widths, and propagate uncertainties through covariance sampling or
bootstrap refits.

Covariance sampling uses a local approximation, while bootstrap refits
provide an alternative route to uncertainty estimation.

Explore
[Blended Line Analysis](examples/Blended%20Line%20Analysis.ipynb)
or the [measurement guide](prism/modeling/lines/measurements/README.md).

### One spectrum, then a whole cube

The same model can be fitted across a collection of datasets,
from independent numerical measurements to integral-field data cubes.

Numerical efficiency is a design priority, from model evaluation
to parallel fitting.

```python
from prism.data import Cube

cube = Cube.from_fits("examples/data/linescube.fits", redshift=0.06)

cube_result = TRF(covariance=False).multifit(
    model=model,
    x=cube.z,
    y=cube.values,
    yerr=cube.err,
    axis=0,
    nproc=4,
)
```

Results retain the spatial layout of the observations, with fitted
models, parameter maps, and per-spectrum diagnostics.

Choose the model's redshift, starting values, and bounds for your
observations before fitting. Covariance estimation can be disabled
when individual parameter uncertainties are not needed.

Independent batch fitting and joint fitting serve different purposes:
fit each dataset separately, or connect datasets through shared parameters.

Explore [Model Data Cube](examples/Model%20Data%20Cube.ipynb)
to go from spectra to spatially resolved measurements.

### Beyond fitting

Prism also provides tools for the steps surrounding model fitting,
particularly when working with astronomical observations:

- Data containers for spectra, images, and integral-field cubes.
- Empirical spectral subtraction with flexible spline-based reshaping.
- Wavelength-dependent point-spread function (PSF) calibration.
- Aperture and PSF-based spectral extraction.
- Spatial image fitting through Astropy fitter adapters.

These tools complement the modeling framework and can also be used
independently.

## Learn by example

The notebooks cover workflows ranging from general-purpose regression
to spatially resolved spectroscopic analysis.

| Example | What you'll learn |
| --- | --- |
| [Custom Components](examples/Custom%20Components.ipynb) | Build, constrain, fit, and save your own models. |
| [Joint Fitting](examples/Joint%20Fitting.ipynb) | Fit multiple datasets with shared parameters. |
| [Line Components](examples/Line%20Components.ipynb) | Build spectral line sets and custom profiles. |
| [Model Single Spectrum](examples/Model%20Single%20Spectrum.ipynb) | Perform a complete spectroscopic analysis. |
| [Operators and Responses](examples/Operators%20and%20Responses.ipynb) | Connect intrinsic models to instrumental responses. |
| [Blended Line Analysis](examples/Blended%20Line%20Analysis.ipynb) | Measure complex features and propagate uncertainties. |
| [Model Data Cube](examples/Model%20Data%20Cube.ipynb) | Fit integral-field observations and recover spatial maps. |
| [Multi-Spectrum Line Extraction](examples/Multi-Spectrum%20Line%20Extraction.ipynb) | Extract measurements across fitted spectra. |
| [Empirical Subtraction](examples/Empirical%20Subtraction.ipynb) | Reshape and subtract reference spectra. |
| [Chromatic PSF](examples/Chromatic%20PSF.ipynb) | Calibrate a wavelength-dependent PSF. |
| [Aperture Correction](examples/Aperture%20Correction.ipynb) | Compare aperture and PSF-based extraction. |

The [notebook guide](examples/README.md) covers bundled data,
prerequisites, and execution notes.

Additional documentation is available for
[fitting](prism/modeling/fitting/README.md),
[line models](prism/modeling/lines/README.md), and
[line measurements](prism/modeling/lines/measurements/README.md).

## What's next?

Prism is under active development, with new capabilities driven
by ongoing scientific applications.

On the horizon:

- Stellar population models.
- A wider choice of minimizers.
- Support for X-ray astronomical datasets.

Feedback, new ideas, and contributions are welcome.
Feel free to
[open an issue](https://github.com/pierpaolocondo/prism-spec/issues)
or
[submit a pull request](https://github.com/pierpaolocondo/prism-spec/pulls).

## Citation

Prism is presented and used in:

**Condò et al. (2026)** — *Super-Eddington accretion and early-stage
feedback in Ton S180*, Astronomy & Astrophysics, 715, A240.

[Paper](https://doi.org/10.1051/0004-6361/202660868) ·
[arXiv](https://arxiv.org/abs/2609.04317) ·
[ADS](https://scixplorer.org/abs/2026A&A...715A.240C)

**If you use Prism to produce scientific results, please cite this work.**

<details>
<summary>BibTeX</summary>

```bibtex
@ARTICLE{2026A&A...715A.240C,
       author = {{Cond{\`o}}, Pierpaolo and {Venturi}, Giacomo and {Parlanti}, Eleonora and {Berton}, Marco and {Congiu}, Enrico and {Tortosa}, Alessia and {Carniani}, Stefano and {Tombesi}, Francesco and {Zana}, Tommaso and {Ricci}, Claudio and et al.},
        title = "{Super-Eddington accretion and early-stage feedback in Ton S180}",
      journal = {\aap},
     keywords = {galaxies: active, galaxies: evolution, galaxies: individual: Ton S180, galaxies: individual: HE0054-2239, galaxies: kinematics and dynamics, quasars: supermassive black holes, Astrophysics of Galaxies, High Energy Astrophysical Phenomena},
         year = 2026,
        month = nov,
       volume = {715},
          eid = {A240},
        pages = {A240},
          doi = {10.1051/0004-6361/202660868},
archivePrefix = {arXiv},
       eprint = {2609.04317},
 primaryClass = {astro-ph.GA},
       adsurl = {https://scixplorer.org/abs/2026A&A...715A.240C},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

</details>

## License

Prism is distributed under the [GPLv3 license](LICENSE).
