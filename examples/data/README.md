# Demonstration data

`fieldstar.fits` contains an isolated point source (3681 × 26 × 26 samples).
`pointsource.fits` contains a compact source and surrounding emission (3681 × 21 × 21 samples).
Both include `DATA` and `VAR` extensions; `VAR` contains variance, not standard deviation.
Fluxes and variances retain their numerical values. Flux density is integrated per spatial pixel, with units recorded in `BUNIT`.

These demonstration copies omit identifying observation metadata and celestial coordinates. Spatial axes use local offsets in arcseconds, with a 0.2 arcsec pixel scale recorded as `PIXSCALE` in the primary header. The original air-wavelength sampling and flux calibration units are retained. They have no absolute sky registration. Removing identifiers does not guarantee that real spectra cannot be recognized.

`psf.fits` is a compact normalized chromatic PSF built from `fieldstar.fits` with the settings in [Chromatic PSF](../Chromatic%20PSF.ipynb). It allows [Aperture Correction](../Aperture%20Correction.ipynb) to run without first fitting the star. To use a revised calibration, rerun the star notebook and set `psfpath` to its output, `results/psf/psf.fits`.

`stellarcube.fits` is a synthetic stellar-population cube (881 × 25 × 25 samples) written by [Synthetic Stellar Cube](../Synthetic%20Stellar%20Cube.ipynb) from E-MILES templates. Besides `DATA` and `VAR`, it stores the true kinematic and population maps (`VELOCITY`, `SIGMA`, `H3`, `H4`, `LOGAGE_MW`, `LOGAGE_LW`, `METAL_MW`, `METAL_LW`, `MASS`) and the initial mass per template (`WEIGHTS`, with grids in `AGES` and `METALS`). The generation settings are recorded in the primary header. The file is not distributed, because E-MILES states no redistribution terms: run the notebook to create it locally.

These files illustrate the methods; they do not specify a source identity, distance or luminosity. Other files in this directory belong to the remaining examples.
