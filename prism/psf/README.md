# PSF and spectral extraction

`prism.psf` exposes `fitimage`, `fitbands`, `fittrends`, `ChromaticPSF`, `aperture`
and `optimal`. `psf.py` implements calibration and chromatic trends;
`extraction.py` implements aperture/optimal extraction and result I/O.

```python
from prism.psf import fitbands, fittrends, ChromaticPSF, aperture, optimal
from prism.psf.extraction import read, write
```

The previous modeling.psf and modeling.extraction import paths have been removed.
Scientific algorithms, pixel geometry, sampling and uncertainty assumptions are
unchanged. See the modeling README for the existing workflow details, now using
the dedicated namespace.


## Scope of the namespace

Spatial profile definitions live in `prism.psf.models`. This package owns the
broader workflow of PSF calibration, chromatic trends and spectral extraction,
which also operates on data and is not only model construction. General spatial
2D fitting is a primary Prism capability and is not restricted to this package.

## Spatial PSF models

`MoffatPSF` and `EllipticalMoffatPSF` in `prism.psf.models` are ordinary Astropy
`Fittable2DModel` subclasses. They expose FWHM directly and use `beta` for the
wing exponent. `amplitude` is peak brightness. The elliptical model has
`fwhm_x`, `fwhm_y` along its rotated principal axes and `theta` in radians.
It remains centrosymmetric; axis labels do not impose major/minor ordering.

Native Astropy Gaussian2D remains supported (its `x_fwhm` and `y_fwhm`
properties already expose the derived FWHM). The chromatic workflow and
compact model persistence are documented under `prism.psf`.
