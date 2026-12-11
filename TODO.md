# Prism 1.0 interface and fitting architecture

- [x] Expose the same live parameter objects through attributes and `params`
  on native components, LineSet, adapted models and compound expressions.
- [x] Add `Dataset` with coordinates, observed values, errors/weights, mask and
  optional response; adapt the current Spectrum view without reapplying its
  original-grid mask. Share the numerical preparation with direct array fits.
- [x] Add `Dataset.predict(model, x=None)` for the observable prediction; retain
  explicit operator pipes and profile-local `instfwhm`.
- [x] Add canonical `components` access without exposing native internal leaves
  as the ordinary user interface. Keep physical components distinct from
  algebraically expanded additive terms and response-folded predictions.
- [x] Implement `jointfit(associations)` with one signature: a named mapping
  from labels to `(model, dataset)` pairs. Reusing a model shares its parameter
  nodes; distinct models have independent nodes unless linked. Do not add
  `sharedfit` or a second shorthand signature.
- [x] Prepare and copy the complete joint graph once, preserving shared nodes
  and cross-dataset links. Assemble global residuals/Jacobian, count unique free
  nodes and retain each dataset's native grid, selection and response.
- [x] Introduce the common `FitResult` contract for single and joint fitting:
  fitted source, observed prediction on original/alternative grids, immutable
  parameter estimates, diagnostics and covariance with explicit free ordering.
  Single-fit inplace updates values only; joint/batch fits copy their graphs.
- [x] Finalize linked-bound policy for the numerical adapters. Compile declared
  affine scalar links to exact free-node intervals, including chains and mapped
  batch controls. Reject incompatible or unsupported target bounds before fitting;
  retain raw constraints for future specialized fitters. Propagate the same
  intervals into line-measurement sampling without clipping the link itself.
- [x] Persist fitted associations, links and covariance, with a complete-graph
  reuse path preserving shared source/response nodes; propagate derived
  measurements using the complete covariance, including cross-dataset terms.
  FitResult.save/load and associations preserve the full graph; per-observation
  line sampling retains external drivers. Saved sessions require scalar nodes,
  declarative links and supported operator reconstruction rules.
- [x] Adapt `multifit` to regular arrays (`axis`) and named Datasets using the
  same local fit preparation. Keep states/optimizations independent; validate
  scalar or per-target initial values and bounds before starting workers.
  Named collections return dictionaries of FitResult snapshots; arrays retain
  compact maps. Source/response links stay local in serial and spawn execution.
- [x] Rename the SciPy default to `TRF`, isolate optional Sherpa loading, and
  silence the routine tied-analytic-derivative notification by default.
- [x] Migrate maintained notebooks to the final interface, then revise them as
  short scientific walkthroughs. Keep regression assertions in tests; retain
  displays that teach parameter/result inspection and meaningful diagnostics.
- [x] Validate full reference workflows from realistic constructor starts,
  including both supported optimizers, different responses/grids, masks,
  cross-dataset links, covariance, serial/parallel batch fits and persistence.
  Beta verification uses a built wheel in an isolated Python 3.11 environment;
  repeat the release checks when dependencies or supported platforms change.

- [x] Keep built-in profile physics explicit; provide analytic total fluxes on
  ready-made line sets and covariance/bootstrap propagation on selections.
- [x] Keep bootstrap summaries in BootstrapResult, add result inspection and
  lightweight parameter loading from sessions; simplify line-file/window setup.

- [x] Separate preset loading, optional filtered export and explicit local-directory
  configuration; keep paths exact and freeze each model's prepared transition table.
- [x] Keep Spectrum working arrays authoritative through copies/cutouts/rebinning,
  with descriptive frame metadata and explicit copies instead of hidden history.

# Deferred improvements

- Benchmark infrastructure time and memory on realistic multi-component fits,
  parameter links and response operators, including joint and batch workflows.
  Compare with Astropy TRF on equivalent supported problems at matched solver
  settings, accuracy and convergence; measure Prism-only capabilities separately.
  Separate preparation/result construction from repeated residual/Jacobian and
  response evaluation, and distinguish infrastructure overhead from optimizer
  evaluation counts. The small two-Gaussian timing is not evidence of scaling.
  Optimize only measured bottlenecks when the practical benefit justifies the
  added complexity, preserving scientific readability and numerical behavior.
- Fine-grid evaluation is available through a rectangular `Response` (`Response.gaussian(fine, fwhm, xout=data_grid)` integrates over the data pixels). Still open: a convenient way to build the fine grid for an arbitrary data grid, analytic profile integrals and selective component refinement where useful.
- Optional initialization and parameter-scaling strategies for difficult fits, benchmarked with both SciPy and Sherpa.
- Rework LMFitter for reliable bounded and linked fits.
- VarPro: consider warm-started NNLS for large template sets. Two-component
  line fits are label-degenerate: restarts can return core and wing swapped at
  equal chi2; an ordering constraint (e.g. wing offset = core offset + negative
  delta) would remove it for any fitter.
- Evaluate an optimized XSPEC-inspired Levenberg–Marquardt implementation against the existing engines.


## Primary native 2D fitting

- Treat general 2D fitting as a primary supported Prism capability;
  retain the current, tested Astropy 2D adapters throughout the migration.
- Extend the native component/evaluation contract to two independent coordinates
  with explicit source coordinates `(x, y)` and observed values `z`.
  Distinguish these coordinates from operator inputs such as `(x, flux)`.
  Keep coordinate preparation distinct from flattening residuals/Jacobian rows.
- Reuse the common numerical problem for SciPy and Sherpa with 2D masks, errors,
  bounds, links, parameter covariance and consistent mutation/copy semantics.
- Make image-coordinate units, axis order, pixel sampling/integration and the
  relationship with PSF calibration explicit. Keep PSF-specific fitting tools
  separate from the general model-fitting contract.
- Validate known-source recovery, analytic/numeric derivatives, linked components,
  masked pixels, serialization and representative image workflows against the
  supported Astropy adapters before changing the default public 2D route.

## Generic core and domain organization

- Keep components, parameter graphs, algebra, constraints, numerical fitting and
  persistence independent of spectral physics. Generic 1D functions already use
  the same native `Component` and fitting engines.
- Astrophysical components live in `prism.modeling.astro` (lines, kinematics,
  stellar populations, AGN); responses and convolutions are generic operators.
  On a concrete non-astronomical case (laboratory, Raman, diffraction peaks),
  split `astro.lines`: profiles, `LineSet` with `position="center"` and the
  post-fit measurements into a generic `spectral` namespace; velocity-based
  `*Lines`, Angstrom transition tables, `LOSVD`, `ssp` and AGN presets stay in
  `astro`. Define the generic unit, position and width conventions from that
  case rather than in advance.
- A future `base` collection may provide elementary generic models. It is not
  required for fitting user-defined functions or for completing this review.
- Extend the generic native coordinate contract to 2D as a primary architecture
  task, retaining the supported Astropy route during implementation.


## Future specialized fitters

- Keep raw model links/bounds and prepared data/residuals independent of the
  solver's supported constraint representation. Additional linear inequalities
  or non-linear constraints may be implemented by a specialized fitter without
  redesigning Dataset, component composition or FitResult.
- When a concrete template/population workflow is adopted, support efficient
  numerical template/coefficient blocks and a validated linear/non-linear split;
  do not require one Python component object per template coefficient.
- Quadratic penalties on linear blocks exist for VarPro (`smoothness`,
  pPXF regularization). Penalties on non-linear parameters, such as pPXF's
  h3/h4 bias, and penalties for the other fitters remain an explicit objective
  extension, retaining separate data-statistic diagnostics. Correlated
  data errors likewise require an explicit residual-weighting extension. These
  are future capabilities, not new requirements for the present 1.0 review.
- Separate the fit statistic from the minimizer. A statistic maps model and
  data to residuals or to a scalar cost; minimizers declare which form they
  require (residual vector: TRF, LM, separable; scalar cost with optional
  gradient: simplex, quasi-Newton, sampling). Support Poisson statistics such
  as Cash/C-stat, for least-squares minimizers through signed deviance
  residuals whose squared sum equals the statistic. Note that a separable
  linear solve is no longer ordinary least squares under Poisson statistics
  and requires iteratively reweighted least squares. Keep penalty terms
  compatible with this split.

## Follow-up from notebook review

- Add a native interface for arbitrary transformations of upstream model values,
  beyond the current operators. Linear native operators now share the
  `apply(values, *parameters)` action (Response, Convolution, LOSVD);
  parameter-dependent matrix operators are no longer a public extension point
  since `LinearOperatorModel` was removed, and non-linear whole-profile
  transforms still use the Astropy route. Define coordinates, parameters, input/output
  grids and boundaries, chain-rule derivatives and session reconstruction; coordinate
  this with operator-aware line selection below. These need not be convolutions.
- Define operator-aware line selection: distinguish instrumental responses from
  physical transformations, retain additive branches and their fitted context,
  and specify the corresponding integration grids before extending select_line.
  Current selections intentionally measure intrinsic line leaves.
- Validate native 2D fitting before replacing the current Astropy spatial route;
  PSF calibration continues to use the tested Astropy adapters for 1.0.
- Evaluate explicit spline edge constraints or curvature regularization only
  when demanded by calibration data; repeated endpoint knots alone do not
  constrain endpoint derivatives.
- On a concrete need (high-resolution X-ray data with feature-rich tables):
  improve `Shift`/`Redshift` on features unresolved by the source sampling.
  For WINE `abs.mod` shifted by 30000 km/s the cubic lattice interpolation
  errs by up to 2-3e-3 in transmission (median 5e-6) at oversample=3. Options:
  an adaptive lattice step, or evaluating the source exactly at x/s.
- On a concrete need: smoother interpolation in `Tabulated`. Options are
  interpolation of log values (geometric mean between nodes, for spectra that
  change by orders of magnitude; needs a positive floor) and PCHIP along each
  axis (monotone, continuous derivative at nodes, 4^d instead of 2^d corners).
  Both depart from XSPEC's linear interpolation: keep linear the default.
- Low priority, only on a concrete need: Gauss-Hermite emission lines. The
  profile and its transform live in LOSVD; a line version would move them to
  lines/profiles.py and refuse instfwhm for h != 0, since a Gauss-Hermite
  profile convolved with a Gaussian is no longer one with the same h3, h4.
  Users can already define it as a custom LineSet profile.
