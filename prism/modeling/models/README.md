# Models

This collection contains specialized continuum, empirical and spatial models,
and AGN factories. The generic component architecture, parameter graph and fitting
engines are native Prism infrastructure. External Astropy models enter it through
`Model.from_astropy`; optional display extensions require explicit activation.

Line profiles, transition tables and native `LineSet` live in `modeling.lines`.
The `nlr`, `blr`, `fe`, `fe_uv` and `balmer` factories build native components from
those tables and profiles. Historical Astropy line subclasses are removed.

## Native spectral models

`FixedTemplate`, `BSpline` and `BalmerContinuum` are native Prism components:
compose them directly, without `Model.from_astropy`. Pass numeric arrays and
parameters in explicitly chosen consistent units; convert Quantities at the
analysis boundary. Bounds, fixed parameters and links use the native interface.

`FixedTemplate(x, y)` interpolates finite samples; gaps in observed data belong
in the fitting mask, rather than as NaNs in the template. Its interpolation is
constructed once. `BSpline(knots, degree=3)` takes the full nondecreasing knot
vector, including repeated boundary knots. Its coefficients `c0`, `c1`, ...
default to one. The sparse basis is prepared once per evaluator/grid and the
profile is `basis @ coefficients`; polynomial extrapolation follows SciPy.
Both components save their reconstruction setup once in a fitted session.

`BalmerContinuum(amplitude=1, temperature=10000, tau=1)` accepts rest-frame
wavelengths in Angstrom, temperature in Kelvin, and returns a wavelength density:

$$F_\lambda=A\frac{B_\lambda(T)}{B_{3646}(T)}
\frac{1-e^{-\tau(\lambda/3646)^3}}{1-e^{-\tau}},\quad\lambda\le3646\,\mathrm{Angstrom}.$$

It is zero redward of the edge. `amplitude` is the blue-side edge density,
independent of temperature and optical depth. At `tau=0` the normalized optical
factor tends to `(lambda/3646)**3`. This intentionally replaces the previous
frequency-density shape evaluated on wavelength coordinates and its different
amplitude normalization; existing Balmer fits require refitting. High-order
Balmer lines remain separate. See the bound-free prescription in
[Kovačević et al. (2014)](https://doi.org/10.1088/0004-637x/783/1/46).
Frequency-coordinate support is deferred.

Spatial models remain ordinary Astropy models.

## Spatial PSF models

`MoffatPSF` and `EllipticalMoffatPSF` in `spatial.py` are ordinary Astropy
`Fittable2DModel` subclasses. They expose FWHM directly and use `beta` for the
wing exponent. `amplitude` is peak brightness. The elliptical model has
`fwhm_x`, `fwhm_y` along its rotated principal axes and `theta` in radians.
It remains centrosymmetric; axis labels do not impose major/minor ordering.

Native Astropy Gaussian2D remains supported (its `x_fwhm` and `y_fwhm`
properties already expose the derived FWHM). The chromatic workflow and
compact model persistence are documented under `prism.psf`.
