# Calibration: re-deriving the radius relations

Guide to re-deriving the granulation–radius relation coefficients from your own
sample of stars with known radii.

## Installation

From the repository root:

```bash
pip install -e ".[calibration]"     # cmdstanpy, arviz, h5netcdf, h5py
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```

## What it does

For a specific background model fitted to your sample of stars, the calibration extra does the following:

1. Reads each star's resulting posteriors and transforms each sample within to `charb` [µHz] and `A_gran` [ppm].
2. Takes the medians of log₁₀(A_gran) and log₁₀(charb) and their 2×2 covariance, 
along with atmospheric parameters $T_\mathrm{eff} and optionally $[\mathrm{Fe}/\mathrm{H}]$.
3. Normalises everything to a chosen reference star
4. Fits the hierarchical regression in `relation_model.stan`
5. Saves the coefficient draws and the reference star as a relation set.

## Input: sample.csv

| Column | Required | Description |
|--------|----------|-------------|
| `name` | Yes | Star identifier; must match its directory under `--results-dir` |
| `radius` | Yes | Radius [R☉] |
| `radius_err` | Yes | 1σ [R☉] |
| `teff` | Yes | Teff [K] |
| `teff_err` | Yes | 1σ [K] |
| `feh` | Optional | [Fe/H] [dex]; if blank, a prior N(−0.10, 0.4) is used |
| `feh_err` | Optional | |

## Usage

```bash
python calibration/derive_relations.py sample.csv \
    --results-dir /path/to/granalyse/results \
    --model H \
    --output-dir ./my_calibration
```

Add `--dry-run` to validate the data without sampling.

| Flag | Default | Purpose |
|------|---------|---------|
| `--model` | `H` | Choose between implemented models `[J,H,T]`|
| `--mission` | `Kepler` | `Kepler` or `TESS` (bolometric correction) |
| `--output-dir` | `calibration_output` | Where the relation set is written |
| `--reference-json` | Perky | Reference star, see [below](#reference-star) |
| `--chains` | 4 | MCMC chains |
| `--iterations` | 10000 | Iterations per chain; one third is warm-up |
| `--adapt-delta`, `--max-treedepth` | 0.95, 12 | Stan sampler settings |
| `--seed`, `--refresh` | | CmdStan seed and progress interval |
| `--save-latent` | off | Also write the per-star latent parameters |

## Output

| File | Description |
|------|-------------|
| `relation_coefficients_<MODEL>.csv` | Global regression coefficient draws |
| `reference_star.json` | The reference star the coefficients belong to |
| `fit_data_<MODEL>_user.csv` | The same draws with chain/draw indices and sampler diagnostics |
| `fit_summary_<MODEL>_user.csv` | Mean, sd, intervals, MCSE, ESS and R-hat per coefficient |
| `fit_diagnostics_<MODEL>_user.txt` | CmdStan `diagnose()` report |
| `fit_<MODEL>_user.netcdf` | ArviZ InferenceData; skipped with a warning if `h5netcdf`/`h5py` are missing |
| `latent_parameters_<MODEL>_user.csv.gz` | Only with `--save-latent` |


## Using your relations

The output directory is a relation set, laid out like those in
`granalyse/radius/relations/`. Point the run config at it:

```yaml
relations:
  rgb: ./my_calibration    # replaces the shipped rgb set
```

- Stars are still matched to `ms_sgb` or `rgb` by $\nu_\mathrm{max}$ (`relation_numax_split`,
  default 283.2 µHz); list both sets to use your own relations for every star.
- Derive every model you fit: a model missing from the set is left out of the
  BMA with a warning.


## Reference star

Perky is a main-sequence star and a sample far from it, such as giants, is
better normalised to a star from that sample. 

Pass one with `--reference-json`,
in the layout of `granalyse/radius/relations/rgb/reference_star.json`:

```json
{
  "name": "KIC 7125569",
  "teff": 4643.5527,
  "radius": 9.2971,
  "feh": -0.2206,
  "models": {"H": {"amp": 449.7731, "charb": 12.0389}}
}
```

- `teff` [K], `radius` [R☉] and `feh` [dex] use the same units as `sample.csv`.
- `amp` and `charb` are the medians of the star's mission-corrected `A_gran`
  [ppm] and the characteristic frequency of the primary granulation component.
- The reference enters as a fixed constant, so choose a star with a well-determined fit and trustworthy reference radius. 

## Runtime

The model samples 5N + 6 parameters (five latent per star, six coefficients), and for a large sample of stars thus takes considerable time.

- 20–200 stars: ~10–30 min per model on a laptop
- 4 000 stars (model H, Mac M2 Pro): ~8.5 h with default settings.

For quicker testing, reduce number of `chains` and `iterations`. 
