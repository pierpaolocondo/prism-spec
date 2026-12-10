# Generic models

Tabulated and empirical components that make no physical assumption: fixed
curves, template mixtures, B-splines and interpolated model grids. Astrophysical
components (lines, kinematics, stellar populations, AGN presets) live in
`prism.modeling.astro`; spatial PSF profiles in `prism.psf.models`. External
Astropy models enter through `Model.from_astropy`.

## Native spectral models

`FixedTemplate`, `Templates`, `BSpline` and `Tabulated` are native Prism components:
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

`Templates(x, templates)` is the linear combination f(x) = Σ_k w_k T_k(x) of
tabulated spectra with shape `(..., len(x))`, such as a stellar population
grid (age, metallicity, wavelength) or empirical Fe II templates. Leading axes
are flattened in C order, and the `weights` property returns the fitted
`w0, w1, ...` on the grid of leading axes. Templates are interpolated like
`FixedTemplate`, once per evaluation grid; the derivative with respect to w_k is
T_k. Weights default to one and are bounded below by zero, as physical mixtures;
template normalization sets their unit. Compose with operators for kinematics,
for example `Templates(x, library) | LOSVD()`. The library is saved in full with
a session.

## Tabulated model grids

`Tabulated(x, spectra, axes, log=(), norm=1., transform=None)` interpolates
spectra computed on a regular grid of physical parameters, such as a
photoionization grid in (log ξ, v_turb, log N_H), as XSPEC table models do.
Where `Templates` mixes discrete spectra with linear weights, here each axis is
a continuous, non-linear parameter. `spectra` has shape `(*axes, len(x))`.
Between the bracketing nodes a_i < b_i the cell fractions are

```text
t_i = (p_i - a_i)/(b_i - a_i)          linear axes
t_i = ln(p_i/a_i)/ln(b_i/a_i)          axes listed in log (OGIP METHOD 1)
I(p, x) = Σ_corners Π_i [t_i or 1 - t_i] S_corner(x)
f = norm I,   or   f = norm exp(-I) with transform='exp'
```

The Jacobian is analytic inside each cell, one-sided at nodes. Parameters are
bounded by their axes and never extrapolated; a single-node axis is a fixed
parameter. Spectra are interpolated linearly in x and are zero outside the
table. `norm` is a linear parameter, solved exactly by `SeparableTRF`; `norm=None`
gives a factor for `source * table`.

```python
from prism.modeling.models import Tabulated

wind = Tabulated.from_ogip('em.mod')                            # atable: norm, photons/keV
absorber = Tabulated.from_ogip('abs.mod')                       # mtable: no norm
absorber = Tabulated.from_ogip('abs.mod', transform='exp')      # etable: exp(-tau)
model = (continuum + wind) * absorber
```

`from_ogip` (alias `from_xspec`) reads OGIP table models natively: x is the
energy-bin centre in keV, and additive tables are converted from photons per bin
to density per keV. Parameter names are lowercased with other characters
replaced by underscores (`log(Q)` becomes `log_q_`); initial values and frozen
parameters follow the file. The file does not say whether a non-additive table
is multiplicative or exponential, so `transform='exp'` must be given for an
etable. The table redshift option is not applied: compose with
`Redshift(z, axis='energy')`, or `Shift` for a velocity, from `prism.modeling.astro`. Additional-parameter spectra and energy-filtered tables raise errors.

Interpolated grids often have several local minima: start from a sensible
point, or use `FittingWithRestarts`, rather than from a grid corner.

## Linear parameters

`BSpline` coefficients, `Templates` weights and the `Tabulated` `norm` are
declared linear: the component is `sum_i p_i g_i(x)`. In `astro`, line fluxes
or amplitudes and the `BalmerContinuum` amplitude are declared too. Custom components declare theirs with
`Component(..., linear_params=('amplitude',))`. `Model.linear_params` lists the
parameters on which the whole expression stays affine: sums, numerators,
operator sources and products with a factor without free linear parameters keep
them; denominators and powers do not. A product of two factors that both have
free linear parameters, such as `spline * templates`, is bilinear and raises an
error: tell the fitter which side to solve linearly. Separable fitters solve
these parameters exactly at each step.
