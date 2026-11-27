## Generating a config for many stars

For large samples, use `make-config` to scaffold the YAML from a CSV/TSV
table of stellar parameters and/or a directory of PDS files:

```bash
# From a star table (delimiter is sniffed automatically):
granalyse make-config --stars my_stars.csv --output config.yaml

# From a directory of spectra (names extracted from filenames):
granalyse make-config --pds-dir data/spectra/ --no-radius-inference

# Both — CSV rows matched to files by extracted star name:
granalyse make-config --stars my_stars.csv --pds-dir data/spectra/
```

Recognised CSV columns: `name`, `pds_file`, `numax`, `logg`, `teff`,
`teff_err`, `feh`, `feh_err`, `mission`, `kind`, `nyquist`.  Any star missing
required fields is written with `null  # FILL IN` placeholders and listed in a
summary; when every star is complete, `load_config` is called automatically to
confirm the file is valid.

Per star this produces `results/<name>/model_<X>_*/` (posterior samples,
evidence, fit summary, PDS/corner/diagnostic figures), a `summary.json` with
the BMA radius and the relation set used, and a top-level `overview.csv`. Completed fits are detected
and loaded on re-runs, so interrupted batches resume cheaply. Set
`skip_replot: true` to also reuse existing figures on resume instead of
regenerating them.

The same steps are available as a Python API:

```python
from granalyse.config import load_config
from granalyse.pipeline import run_pipeline

run_pipeline(load_config("config.yaml"))
```

Input spectra are two-column ASCII files (frequency [µHz], power density
[ppm²/µHz]), e.g. KASOC power spectra.

## Notes on methodology

- **Correlated inference** (default): granulation amplitudes and timescales
  follow the Kallinger et al. (2014) relations at the sampled νmax, with
  fitted scatter factors. Set `correlated_inference: false` to fit them freely.
- **Peakbogging mode**: a background-only likelihood with a mixture treatment
  of the oscillation region (`pulsation_model: Peakbogging`).
- **Simulations** (`kind: simulation`, e.g. STAGGER/CO5BOLD spectra) are fit
  through the same pipeline with νmax from log g/Teff (or given directly) and no
  instrumental systematics masking. νmax is held fixed at that value by default
  (`fix_numax: true`); set `fix_numax: false` to fit it. `fix_numax` can also be
  set for real stars, and requires `correlated_inference: false`. Simulation
  fluxes are bolometric, so `a_gran` is the quadrature sum of the normalised
  amplitudes without passband correction, and no Teff is needed. No apodisation
  correction is applied (eta = 1), as the simulated flux is sampled instantaneously.
  With `pulsation_model: Gaussian`, simulations default to `likelihood: mixture`,
  the mixed-model likelihood of Larsen et al. (2025b),
  ln L = Σᵢ [p(νᵢ) ln L₁ᵢ + (1 − p(νᵢ)) ln L₂ᵢ]: each bin's model log-likelihood
  L₁ is weighted by a sigmoid p(ν) (1 below ~2 νmax, falling above it), and L₂ is
  the same χ² density with a constant mean of 1 % of the power near νmax. This
  lowers the weight of the high-frequency end of the spectrum, where simulation
  artefacts can dominate. The L₂ part does not depend on the model, so it shifts
  every model's evidence by the same constant. Results are written to `*_mixture`
  result directories. Set `likelihood: chi2` to fit a simulation with the plain χ²
  likelihood used for stars. (The NSGF code used for Larsen et al. 2025b summed the bins
  before applying the sigmoid, which reduced its "mixture" to plain χ².)


## Radius relations

Two sets of granulation-radius relations are shipped. Each star is matched to one
automatically by its νmax, the split set by the Kepler long-cadence Nyquist frequency, so no user input is needed:

| Set | Used for | Calibrated on | Reference star |
|-----|----------|---------------|----------------|
| `ms_sgb` | νmax ≥ 283.2 µHz | main-sequence and subgiant stars (Larsen et al. 2026b) | Perky (KIC 6106415) | 
| `rgb` | νmax < 283.2 µHz | red-giant-branch stars (Larsen et al. in prep.) | KIC 7125569 |

Granalyse warns when a radius is extrapolated: below νmax = 2.5 µHz (the tip of the RGB) 
and above 3000 µHz (where the granulation timescales decouple from νmax).
See the source papers for details. Both sets were derived from fits made with the corrected
likelihood of October 2026, so the `ms_sgb` coefficients differ slightly from those published in Larsen et al. (2026b).

The `rgb` set is calibrated on first-ascent giants only.
Granalyse can analyse the granulation background in power spectra of core-helium-burning stars,
but is unable to distinguish them automatically, and hence if radius inference is enabled for such stars,
the resulting radii will carry a mass-dependent bias.

To use relations of your own instead, see [calibration/](../calibration/README.md).

## Advanced

- **HPC batch runs**: a SLURM array-job workflow for large samples lives in
  [hpc/](../hpc/README.md). The general user does not need it.
- **Re-deriving the relations**: with your own calibration sample (stars with
  known radii), see [calibration/](../calibration/README.md). Requires the
  `[calibration]` extra and a CmdStan toolchain. The result replaces a shipped
  set through the `relations` config key.