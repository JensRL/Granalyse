# Additional use details

## Input

Stellar power-density spectra should be two-column ASCII files: frequency [µHz] and power density
[ppm²/µHz], e.g. KASOC `.pow` files. 

Stars are listed in the config file under
`stars:`, or in a CSV/TSV table with the same fields that `make-config` turns into that list (§ Many stars):

| Column | Required | Description |
|--------|----------|-------------|
| `name` | Yes | Star identifier; names the result directory |
| `pds_file` | Yes | Path to the spectrum |
| `numax` | Yes: either `numax`, or `logg` + `teff` | $\nu_\mathrm{max}$ [µHz] |
| `logg` | Optional | log g [dex]: used with `teff` if no $\nu_\mathrm{max}$ is specified |
| `teff` | For radius inference + bolometric correction of amplitudes | Teff [K]; without it, `a_gran` is not reported |
| `teff_err` | For radius inference + bolometric correction of amplitudes | 1σ [K]; without it, `a_gran` errors exclude Teff contribution |
| `feh` | Optional | [Fe/H] [dex]; if missing, a population prior N(−0.10, 0.40) is used |
| `feh_err` | Optional | 1σ [dex]; defaults to 0.2 dex |
| `mission` | Optional | `Kepler` (default) or `TESS`; sets the bolometric correction. Systematics masking is implemented for Kepler |
| `kind` | Optional | `star` (default) or `simulation` |
| `nyquist` | Optional | [µHz]; default assumes the highest frequency in the spectrum |

In the config, a given star can set `bin_resolution`, `low_frequency_cut`, `fix_numax` and `likelihood` uniquely for it. 

Running granalyse directly from Python is possible, pointing to a prepared config file:

```python
from granalyse.config import load_config
from granalyse.pipeline import run_pipeline

run_pipeline(load_config("config.yaml"))
```

## Many stars

The standard route is a CSV/TSV star table with one row per star and the columns of § Input:
`name`, `pds_file`, `numax` (or `logg` + `teff`), and `teff` + `teff_err` for radius inference.
One command checks the table, then writes and validates the config:

```bash
granalyse make-config --stars my_stars.csv --output config.yaml
```

A missing column or blank required field stops `make-config` with a list of what is missing.
Relative `pds_file` paths are read from the folder Granalyse is run in.

Without a table, start from a folder of spectra and fill in the stellar parameters by hand:

```bash
granalyse make-config --pds-dir data/spectra/
```

Every two-column ASCII file in the folder is taken as a spectrum, and star names come from the
file names. The parameters are written as `null  # FILL IN`.

## Output

Per star, `results/<name>/` holds `model_<X>_*/` (posteriors, evidence, fit
summary, figures), `summary.json` (evidences, preferred model, BMA radius and
relation set) and the radius posteriors. 

A top-level `overview.csv` collects all stars.

Completed fits are loaded on re-runs, so interrupted batches resume;
`skip_replot: true` also reuses existing figures. 


## Fitting options

| Key | Default | Effect |
|-----|---------|--------|
| `correlated_inference` | `true` | Granulation amplitudes and timescales are tied to the sampled $\nu_\mathrm{max}$ following Kallinger et al. (2014), with inferred scatter parameters; `false` fits amplitudes and timescales independently |
| `pulsation_model` | `Gaussian` | A Gaussian envelope represents the oscillation excess. Alternative is `Peakbogging`: a mixed-model likelihood setup which describes the pulsations as individual noise peaks atop the background |
| `fix_numax` (per star) | `false`; `true` for simulations | Lock $\nu_\mathrm{max}$ at its input value; requires `correlated_inference: false` |
| `likelihood` (per star) | `chi2`; `mixture` for simulations | See below |

**Simulations** (`kind: simulation`, e.g. STAGGER or CO5BOLD spectra) differ from stars in that:

- $\nu_\mathrm{max}$ (given, or from log g and Teff) is held fixed
- There is no systematics masking or apodisation correction (η = 1)
- The simulation flux is bolometric, so `a_gran` has no passband correction
- The default `mixture` likelihood (Larsen et al. 2025b) down-weights bins above
  ~2 $\nu_\mathrm{max}$ where simulation artefacts can dominate through the sigmoid $p(\nu)$. 
  Results go to `*_mixture` directories;  `likelihood: chi2` uses the plain χ² as for stars.


## Radius relations

Each star gets a relation set by its $\nu_\mathrm{max}$, split at 283.2 $\mu$Hz, the Kepler
long-cadence Nyquist frequency:

| Set | Used for | Calibrated on | Reference star |
|-----|----------|---------------|----------------|
| `ms_sgb` | νmax ≥ 283.2 µHz | main-sequence and subgiant stars (Larsen et al. 2026b) | Perky (KIC 6106415) |
| `rgb` | νmax < 283.2 µHz | red-giant-branch stars (Larsen et al. in prep.) | KIC 7125569 |

- Granalyse warns when extrapolating: below νmax = 2.5 µHz (the tip of the RGB) and
  above 3000 µHz (where the granulation timescales decouple from $\nu_\mathrm{max}$).
- `rgb` is calibrated on first-ascent giants only. Core-helium-burning stars
  are not identified automatically, so their radii carry a mass-dependent bias and should not be trusted.

## Advanced

- **HPC batch runs**: SLURM array jobs on the Grendel cluster for large samples, see [hpc/](../hpc/README.md).
- **Own relations**: re-derive the granulation-radius relations from your own sample of stars, see [calibration/](../calibration/README.md).