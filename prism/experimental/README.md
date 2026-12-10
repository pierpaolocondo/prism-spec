# Experimental numerical solvers

Import `LMFitter` explicitly from `prism.experimental`. It is not part of the
supported default fitter surface: bounded LM still requires the redesign
documented in TODO.md.

`SeparableTRF` moved to `prism.modeling.fitting` and now returns a `FitResult`
like TRF. `inspect_separable` was removed: `Model.linear_params` lists the
linear block, and `fit_info['n_linear']`/`['n_nonlinear']` report the partition.
