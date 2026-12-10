# Astrophysical models

`prism.modeling.astro` collects the components and operators that carry
astrophysical physics: transition tables, velocities, redshifts, stellar
populations and AGN emission. They are ordinary Prism components and operators,
composed with the generic ones of `prism.modeling`, `models` and `operators`.

| Module | Contents |
| --- | --- |
| `lines` | Line profiles, `LineSet`, `GaussianLines`/`LorentzianLines`/`VoigtLines`, transition tables, and post-fit `select_line`, `measure_line`, `sample_line_measurements` (see `lines/README.md`). |
| `kinematics` | `Shift` and `Redshift` of a whole spectrum, `LOSVD` broadening. |
| `stellar` | `SSPGrid` libraries, the `ssp` preset and `StellarPopulations`. |
| `agn` | Line-set presets `nlr`, `blr`, `fe`, `fe_uv`, `balmer` and `BalmerContinuum`. |

Every public name is importable from the package:

```python
from prism.modeling.astro import GaussianLines, LOSVD, Redshift, ssp, select_line
```

## Kinematics

Velocities follow the line-profile convention
λ_obs = λ_rest (1+z) exp(v/c): a redshift z and a velocity v scale the spectral
axis by s = (1+z) exp(v/c), a translation by D = ln(1+z) + v/c in t = ln λ.

### Velocity broadening

- `LOSVD(offset, sigma, moments=2, redshift=0, **h)` is the stellar velocity
  kernel. Velocities follow the line-profile convention
  λ_obs = λ_rest (1+z) exp(v/c). The analytic Gauss–Hermite transform is
  evaluated at ω − i, which includes the 1/D factor conserving flux density per
  unit wavelength; pPXF omits this factor, a difference of order v/c in
  amplitude and σ²/c in velocity. `moments=2` is a Gaussian; larger values add
  `h3 … h_moments`. The series integrates to 1 + √6/4·h4.

`LOSVD` uses the FFT lattice of `operators.Convolution` (see
`operators/README.md`); its default bounds are offset (−2000, 2000) km/s,
sigma (0, 1000) km/s and h_n (−0.3, 0.3), with `redshift` fixed.

### Shifts

`Shift(offset=0., redshift=0., axis='wavelength', conserve=True)` scales the
spectral axis by s = (1+z) exp(v/c), the convention of the line profiles and
`LOSVD`; `Redshift(redshift)` is the same operator with z alone, as XSPEC's
`zashift`. In t = ln x the shift is a translation by D = ln(1+z) + v/c:

```text
t_obs = t + sign D               sign = +1 (axis='wavelength'), -1 (axis='energy')
g(t)  = c(D) f(t - sign D)       c = exp(-sign D) if conserve else 1
```

`conserve=True` keeps the integrated flux of a density; use `conserve=False`
for transmissions and other factors. Time dilation and distance dimming belong
to the source normalization. Use one `Shift` for a combined shift: a chain of
operators interpolates once per step.

```python
model = table | Redshift(0.0619, axis='energy')
outflow = Shift(offset=-30000., axis='energy', conserve=False)
outflow.offset.bounds = (-60000., 0.)
model = (continuum + emission)*(absorber | outflow)
```

The source is evaluated once per fit on a lattice uniform in ln x that covers
every shift allowed by the bounds, so free `offset` (default bounds ±2000 km/s)
and `redshift` (fixed by default) need finite bounds; wide bounds lengthen the
lattice. Each evaluation interpolates the lattice with four-point Lagrange
weights, whose derivative gives an analytic Jacobian. For a smooth line of
σ = 6 pixels the error is ~5e-7 of the peak at the default `oversample=3`,
falling as oversample⁻⁴. Features unresolved by the source sampling, such as
absorption lines one table bin wide, interpolate less accurately: for the WINE
`abs.mod` table shifted by 30000 km/s the largest error was 2e-3 in
transmission (median 5e-6), 2e-4 at `oversample=48`. Instrumental responses
usually smooth such errors away; check `oversample` when they do not.

## Stellar populations

A simple stellar population (SSP) spectrum S_k(lambda) is the light of stars
formed in one burst with age and metallicity k, per solar mass formed. A galaxy
spectrum is the non-negative mixture f = sum_k w_k [LOSVD * S_k], so the weights
are masses formed, in data flux units over library units.

- `SSPGrid(wave, spectra, axes, mass=None, fwhm=None)` holds the library:
  spectra with shape `(*grid, n_wave)`, ordered axes such as `age` (Gyr) and
  `metal` ([M/H]), the present-day mass per mass formed and the library FWHM.
  `SSPGrid.from_ppxf(path)` reads pPXF's `.npz` libraries; `select(wave=...,
  age=..., metal=...)` cuts the grid. Libraries are not distributed with Prism.
- `ssp(grid, redshift=0, moments=2)` returns `Templates | LOSVD`, evaluated at
  observed wavelengths. The instrumental line-spread function belongs to the
  dataset response; because the spectra already have the resolution
  `grid.fwhm`, the response should broaden by the quadrature difference with
  the instrument, (1 + z) times the library FWHM.
- `StellarPopulations(grid, weights, window=None)` turns weights with shape
  `(..., *grid.shape)`, single fits, maps or samples, into present-day `mass`,
  `light` (mean flux density in the rest-frame `window`), `mean(axis,
  weighting='mass'|'light', log=False)` (pPXF's weighted <log age> and <[M/H]>),
  `mass_to_light()` and `sfh()`, the mass formed per year in age bins. `save()`
  writes a FITS file with the weights, the grid table and the summary maps,
  separate from the fit results.

```python
from prism.modeling import Response
from prism.modeling.astro import SSPGrid, StellarPopulations, ssp
from prism.modeling.fitting import Dataset, SeparableTRF, smoothness

grid = SSPGrid.from_ppxf('spectra_emiles_9.0.npz').select(wave=(4500, 5900))
model = ssp(grid, redshift=0.02, sigma=150.)
fwhm_library = 1.02*np.interp(wave/1.02, grid.wave, grid.fwhm)     # observed frame
lsf = Response.gaussian(wave, np.sqrt(fwhm_instrument**2 - fwhm_library**2))
fitter = SeparableTRF(penalty=smoothness('ssp', delta='auto'))
result = fitter(model, Dataset(wave, flux, yerr=error, response=lsf))
populations = StellarPopulations(grid, result.model['ssp'].weights, window=(5000, 5500))
populations.mean('age', log=True)           # <log10(age/Gyr)>, mass weighted
```

Uncertainties follow from the same summaries of bootstrap or Monte Carlo
weights: the covariance of non-negative weights at their bounds does not
describe them. Without regularization the weights are sparse and individually
unstable: kinematics and light-weighted means stay robust, while mass-weighted
ages, masses and M/L can be biased at low signal-to-noise, and star formation
histories need `smoothness`, with `delta='auto'` for spectra of different
quality. At low signal-to-noise the penalty dominates and the means drift
towards the grid averages: bin such spectra before deriving populations.

## AGN emission

`nlr`, `blr`, `fe`, `fe_uv` and `balmer` build native line sets from Prism's
packaged AGN transition tables (see `lines/README.md`).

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

## Migration from `prism.modeling.lines` and `prism.modeling.models`

Astrophysical names moved here; the generic core no longer exports them.
Saved models and sessions are unaffected: their YAML tags name Prism
recipes, not module paths.

| Before | Now |
| --- | --- |
| `prism.modeling.lines` (and `.measurements`, `.profiles`, `.tables`) | `prism.modeling.astro.lines` |
| `from prism.modeling import LineSet, select_line, measure_line, LOSVD, Shift, Redshift` | `from prism.modeling.astro import ...` |
| `prism.modeling.operators.LOSVD`, `operators.shift` | `prism.modeling.astro.kinematics` |
| `prism.modeling.models`: `SSPGrid`, `ssp`, `StellarPopulations` | `prism.modeling.astro.stellar` |
| `prism.modeling.models`: `nlr`, `blr`, `fe`, `fe_uv`, `balmer`, `BalmerContinuum` | `prism.modeling.astro.agn` |
| `prism.modeling.models`: `MoffatPSF`, `EllipticalMoffatPSF` | `prism.psf.models` |
| `prism.modeling.models.get_components`, `ModelComponents` | `prism.modeling.get_components` |
| `prism.modeling.models.serialization` | `prism.modeling.serialization` |

`prism.modeling.models` keeps the generic `FixedTemplate`, `Templates`,
`BSpline` and `Tabulated`.
