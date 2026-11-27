"""Posterior summary statistics, amplitude normalisation, and result file output."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from .models import get_model
from .priors import gran_a, gran_b, gran_d

_GRAN_FUNCS = {"a": gran_a, "b": gran_b, "d": gran_d}

# Bolometric amplitude correction A_bol = (Teff/T0)^alpha * A_mission:
# mission -> (T0 [K], alpha), Lund (2019, MNRAS 489, 1072), Table 1
BOL_CORR = {"Kepler": (5934.0, 0.80), "TESS": (4714.0, 0.81)}


def pos_uncs(samples):
    """(upper, lower) 1-sigma uncertainties from the 16th/84th percentiles."""
    sort = sorted(samples)
    idx = int(len(sort) * 0.16)
    min_unc = np.median(samples) - sort[idx]
    max_unc = sort[len(sort) - idx] - np.median(samples)
    return max_unc, min_unc


def save_fit_params(fit, model=None):
    """Median and 1-sigma uncertainties for all fitted parameters; in
    correlated mode the physical granulation parameters are reconstructed
    from the sampled numax and scatter factors."""
    if model is None:
        model = get_model(fit.model)

    res_dict = {}
    fitdata = {k: jnp.asarray(v) for k, v in fit.fitdata.items()}

    for param in fit.fitparams:
        samples = fitdata[param]
        res_dict[param] = [
            jnp.median(samples).item(),
            *pos_uncs(np.asarray(samples)),
        ]

    if fit.corr_inference:
        numax = fitdata["numax_fit"]
        for param in ("a", "b", "d"):
            if param in model.corr_computed:
                scat = fitdata[f"sigma_{param}"]
                samples = _GRAN_FUNCS[param](numax, scat)
                res_dict[param] = [np.median(samples), *pos_uncs(np.asarray(samples))]

    return pd.DataFrame(res_dict)


def total_gran_amp(norms, teff, teff_err, mission, bolometric=False):
    """Bolometric total granulation amplitude a_gran [ppm] from the normalised
    component amplitudes (each [median, +err, -err]); first-order asymmetric
    error propagation, including the Teff error.

    bolometric=True: the amplitudes are already bolometric (simulations), so no
    passband correction is applied and Teff is not used."""
    if bolometric:
        cbol, alpha, teff, teff_err = 1.0, 0.0, 1.0, 0.0
    else:
        t0, alpha = BOL_CORR[mission]
        cbol = (teff / t0) ** alpha
    vals = np.array([n[0] for n in norms])
    root = np.sqrt(np.sum(vals**2))
    a_gran = cbol * root
    grad = cbol * vals / root
    d_teff = alpha * a_gran / teff * teff_err
    errs = [np.sqrt(np.sum((grad * np.array([n[i] for n in norms])) ** 2) + d_teff**2)
            for i in (1, 2)]
    return [a_gran, *errs]


def warn_missing_teff(star):
    """One-line warning when a_gran cannot be given, or lacks the Teff error."""
    if star.kind == "simulation":
        return  # bolometric a_gran, no Teff needed
    if star.teff is None:
        print(f"  WARNING: no Teff for {star.name}; a_gran not given, "
              "only normalised component amplitudes.")
    elif star.teff_err is None:
        print(f"  WARNING: no teff_err for {star.name}; a_gran errors exclude Teff.")


def compute_normalised_amplitudes(fit, model=None):
    """Add normalised amplitudes (a_norm, c_norm, e_norm as applicable) and the
    total granulation amplitude a_gran to fit.fitresults. """
    if model is None:
        model = get_model(fit.model)

    norm = model.norm_factors(fit)
    res = fit.fitresults

    for p in model.amp_components:
        vals = res[p]
        fit.fitresults[f"{p}_norm"] = [vals[0] / np.sqrt(norm[p]),
                                       vals[1] / np.sqrt(norm[p]),
                                       vals[2] / np.sqrt(norm[p])]

    norms = [fit.fitresults[f"{p}_norm"] for p in model.amp_components]
    if fit.kind == "simulation":
        fit.fitresults["a_gran"] = total_gran_amp(norms, None, None, None, bolometric=True)
    elif fit.teff is not None:
        fit.fitresults["a_gran"] = total_gran_amp(norms, fit.teff, fit.teff_err or 0.0,
                                                  fit.mission)
    return fit


def save_run_output(fit, samples, cov, evidence, evidence_err, model=None):
    """Write FitData/Evidence/Covariances files, compute and write FitResults.

    Output files:
      FitData_model_X.csv     equal-weight posterior samples (linear scale)
      Evidence_model_X.txt    log-evidence and error
      Covariances.csv         weighted posterior covariance matrix
      FitResults_model_X.csv  medians, uncertainties, normalised amplitudes, a_gran
    """
    if model is None:
        model = get_model(fit.model)

    os.makedirs(fit.respath, exist_ok=True)

    fit_data = pd.DataFrame(samples)
    fit_data.columns = fit.fitparams
    for param in fit.logPars:  # back to linear space
        fit_data[param] = 10 ** fit_data[param]
    fit_data.to_csv(fit.fitdatafile, index=False, header=True, float_format="%.6g")
    fit.fitdata = fit_data

    with open(os.path.join(fit.respath, f"Evidence_model_{model.name}.txt"), "w") as f:
        f.write(f"{evidence:.3f} {evidence_err:.3f}")

    cov_df = pd.DataFrame(np.asarray(cov), index=fit.fitparams, columns=fit.fitparams)
    cov_df.to_csv(os.path.join(fit.respath, "Covariances.csv"))

    fit.fitresults = save_fit_params(fit, model=model)
    fit = compute_normalised_amplitudes(fit, model=model)
    fit.fitresults.to_csv(fit.fitresultsfile, index=False, header=True)
    return fit
