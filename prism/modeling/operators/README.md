# Spectral operators and instrumental responses

An operator transforms a whole model spectrum: `source | operator` evaluates
the source, then applies the operator. Operators are linear in the source
values and may depend non-linearly on their own parameters. Every operator
implements one action, `apply(values, *parameters)`, on values of shape
`(n_in,)` or `(n_in, k)`, so model spectra and source Jacobian columns pass
through the same call:

```text
observed = R @ intrinsic
observed_jacobian = R @ intrinsic_jacobian
```

Each operator chooses the grid on which its source is evaluated for the
requested output coordinates. Nested operators keep their own grids, and
factors before and after an operator are never reordered.

| Operator | Parameters | Use |
| --- | --- | --- |
| `Response` | none | Fixed matrix from a model grid to a data grid: instrumental line-spread functions, pixel integration, any fixed linear map. |
| `Convolution` | kernel parameters | Convolution with a parameterized kernel in x or ln x. |

Kinematic operators (`LOSVD`, `Shift`, `Redshift`) share this contract and
live in `prism.modeling.astro`.

A general grid-preserving, possibly non-linear profile transform can be adapted
from an Astropy model with `evaluate(x, flux, *parameters)` and applied with `|`.
It receives the whole upstream profile; the expression then uses a numerical
Jacobian, and saving it requires a reconstruction rule.

## Response

A `Response` is a fixed sparse matrix `R` with shape `(len(xout), len(x))`.
Rows index the data grid `xout`, columns the model grid `x`; `xout` defaults to
`x` for a square matrix. The matrix acts on sampled densities: no normalization
is applied, and flux leaving the band is lost. Grids are numeric, in the unit of
the model coordinate.

```python
rsp = Response(matrix, x, xout=None)                      # explicit matrix
rsp = Response.gaussian(x, fwhm, xout=None)               # Gaussian LSF
rsp = Response.from_instrument('MUSE-WFM', x, redshift=z) # registered calibration
rsp = Response.from_fits(filename, x=None, redshift=0.)   # saved response or calibration
rsp.save(filename)
model = source | rsp            # or Dataset(x, y, response=rsp)
blurred = rsp(values)           # direct action on values sampled on rsp.x
```

In a fit the matrix is prepared once and applied to the spectrum and to all
Jacobian columns in one sparse product. When the prediction is requested on a
grid other than `xout`, for example for a plot or a masked subset, it is
linearly interpolated from `xout`, and is zero outside it. This is point
sampling, not integration over new bins; the interpolation is folded into the
prepared matrix.

### Gaussian line-spread function

`Response.gaussian` spreads each model sample into a Gaussian of the given FWHM,
centred on it, and integrates it over the data bins:

```text
P[i,j]      = Gaussian of width sigma(x_j), centred on x_j, integrated over data bin i
R[i,j]      = P[i,j] * width_x[j] / width_xout[i]
sigma       = FWHM / (2 sqrt(2 ln 2))
```

Bin edges are midpoints between centres, extended half a step at each end.
`fwhm` is in units of `x`, evaluated at the model samples: a number, an array
matching `x`, or a function of `x` (`lambda w: w/R` for a resolving power R).
Each column then sums, weighted by bin widths, to the probability retained in
the band. Only bins within eight sigma are visited (omitted mass below 1.3e-15).

With `xout` coarser than `x`, the model is evaluated on the fine grid and
integrated over the data pixels. Model samples are point values, so the error
of this integration falls as the square of the fine step; the tests check it
against an analytic convolution averaged over pixels. With `xout = x` the
model is sampled at the pixel centres, adequate when features are well
resolved by the pixels.

### Calibrations, frames and windows

A calibration stored in a file or in the instrument archive is in the observed
frame. `redshift` maps it to a rest-frame model, `x = x_stored/(1+z)`; the
matrix itself is unchanged, because rescaling a grid leaves the ratios of its
bin widths unchanged. Leave `redshift=0` for observed-frame data and for a file
saved from a response already in the model frame.

Passing the data points `x` to `from_instrument` or `from_fits` keeps only the
data rows that predict them and the model samples that feed those rows, so
contributions from just outside a fitting window are retained. For a square
calibration the points must lie within half a step of its grid, one per bin; a
frame mismatch is an error, not a reason to widen the tolerance. No model grid
is invented beyond the stored calibration: at its boundary, missing
contributions remain missing.

Select or mask observed samples after the response: dropping model samples
removes flux that should reach the retained pixels.

### Instrument archive

`prism.modeling.operators.archive` keeps named calibrations. Package defaults
live in `resources/responses`; user calibrations in `~/.prism/instruments`
override them. Register a response with `rsp.save(path)` followed by
`add_response_to_archive(name, filename)`; list them with `list_instruments()`.

## Convolution operators

`Convolution` computes g(t) = ∫ K(D) f(t − D) dD in t = x or
t = ln x. The source is evaluated on a uniform lattice in t, anchored on the
requested coordinates and extended by the largest kernel offset. Real FFTs with
zero padding perform the convolution without periodic wrap-around, and
four-point Lagrange weights sample the result on the requested coordinates.
Requested coordinates that are uniform in t with the lattice step need no
interpolation. `oversample` (default 3) sets lattice points per smallest
requested spacing; the interpolation error falls roughly as oversample⁻³.

- `Convolution(kernel, support, coordinate='linear'|'log')` samples a
  one-input `Component` of the offset over ±support. The kernel acts as a
  density in t and is not normalized. A kernel derivative gives analytic
  Jacobians; otherwise only the kernel parameters are differentiated numerically.
- The lattice range follows the parameter bounds: free shift or width
  parameters need finite bounds; tighter bounds shorten the lattice.
- Subclasses may supply an analytic kernel transform, as
  `prism.modeling.astro.LOSVD` does (see `astro/README.md`).

The FFT action costs about the same for any dispersion. For 150 source columns
on an 881-pixel MUSE-like grid it took ~4 ms, against 3–20 ms for a sparse
Gaussian matrix rebuilt for σ = 50–300 km/s. Matrices remain the right tool
for kernels that vary along the spectrum, such as instrumental responses.

## Storage

Responses use Prism's versioned `PRISMLIN` FITS format: CSR arrays, numeric
grids and FITS checksums. It is not an OGIP RMF.

```python
rsp.save('response.fits')
rsp = Response.from_fits('response.fits')
model.save('fit.fits', operator_file='response.fits')
```

A session stores relative resource paths and content fingerprints. By default,
direct matrices use files named from the session root and a fingerprint, and
identical resources are reused. Move the session and resources together,
preserving their layout. `operator_file=` selects one resource path (relative
to the session directory) and requires exactly one response.

A response read from the archive keeps its recipe (instrument, data points and
redshift) instead of a matrix file. Loading rebuilds it and verifies the
fingerprint, rejecting a changed calibration; `operator_file=` saves an
independent snapshot. Session overwrite never replaces a different existing
resource, and writes replace the destination only after successful completion.

`Convolution` and the kinematic operators of `astro` are saved as settings and parameters; a custom
`Convolution` kernel is a named `Component`, supplied through
`load_model(..., components=...)`. Other operators require an explicit
reconstruction rule and are never silently frozen. Missing resources, checksum
failures and changed fingerprints raise errors rather than substituting an
unconvolved source.

## Migration from the former response classes

`Response` replaces `LinearOperatorModel`, `InstrumentResponse` and
`SpectralResponse`:

| Before | Now |
| --- | --- |
| `LinearOperatorModel(matrix, x=x, xout=xout)` | `Response(matrix, x, xout)` |
| `InstrumentResponse.from_fixed_fwhm(x, fwhm)` | `Response.gaussian(x, fwhm)` |
| `from_fixed_sigma(x, s)`, `from_fixed_resolution(x, R)` | `Response.gaussian(x, s*2.3548)`, `Response.gaussian(x, lambda w: w/R)` |
| `from_variable_gaussian_resolution(x, lam, R)` | `Response.gaussian(x, x/np.interp(x, lam, R))` |
| `SpectralResponse(instrument='MUSE-WFM', wave=x, redshift=z)` | `Response.from_instrument('MUSE-WFM', x, redshift=z)` |
| `SpectralResponse(instrument=ir, wave=x)` | the response itself, or `Response.from_fits(file, x=x)` |
| `InstrumentResponse(...).save_and_register(name)` | `rsp.save(path)` then `add_response_to_archive(name, filename)` |

The matrices are unchanged: the Gaussian law, the window kept around requested
points and the archive cropping reproduce the former results exactly. Removed:
`flexible=False` (evaluation off `xout` always interpolates), `renormalize`
(legacy row normalization), unit-bearing operator grids, parameter-dependent
`LinearOperatorModel` subclasses, and `source | response` on Astropy
expressions with `install_pipe_patch()`; convert the source with
`Model.from_astropy` first. Saved operator files and sessions from the former
classes still load and are verified, except renormalized or non-flexible
archive recipes.
