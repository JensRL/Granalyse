"""BackgroundModel: everything one granulation background model needs to plug
into the pipeline.

One instance bundles a model's parameter list, initial guesses, prior blocks,
likelihood functions, normalisation, and ordering constraint. A new model is
added by creating one BackgroundModel instance and registering it.
"""

from dataclasses import dataclass, field
from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np


# Common (non-model-specific) fit parameters appended after the granulation
# parameters, in canonical order.
COMMON_PARAMS = ["W", "Posc", "sigma", "a2", "b2"]
COMMON_LABELS = {
    "W": r"$W$ [ppm$^2/\mu$Hz]",
    "Posc": r"$P_{osc}$ [ppm]",
    "sigma": r"$\sigma$ [$\mu$Hz]",
    "a2": r"$a2$ [ppm]",
    "b2": r"$b2$ [$\mu$Hz]",
    "numax_fit": r"$\nu_{max}$ [$\mu$Hz]",
    "beta": r"$\beta$",
    "H": r"$H$",
    "sigma_a": r"$\sigma_a$ [ppm]",
    "sigma_b": r"$\sigma_b$ [$\mu$Hz]",
    "sigma_d": r"$\sigma_d$ [$\mu$Hz]",
}

# Granulation parameters replaced by scatter factors in correlated inference.
CORR_RENAMES = {"a": "sigma_a", "b": "sigma_b", "d": "sigma_d"}


def xi_analytic(exponent):
    """Analytic Harvey normalisation factor (Karoff et al. 2013)."""
    return 2 * exponent * np.sin(np.pi / exponent) / (2 * np.pi)

# Normalisation of the activity term, a Harvey profile with fixed exponent 2
XI_ACT = 2 / np.pi

def xi_clipped(exponent):
    """xi_analytic with the exponent clipped to [1.1, 20], for vectorised use
    on posterior samples."""
    return xi_analytic(np.clip(exponent, 1.1, 20.0))


# ==================== Common PDS terms shared by all models ====================
def activity(nu, a2, b2):
    """Activity component: Harvey profile with fixed exponent 2."""
    return XI_ACT * (a2**2 / b2) / (1 + (nu / b2) ** 2)


def oscillation_envelope(nu, numax_fit, Posc, sigma):
    """Gaussian oscillation power excess."""
    return Posc * jnp.exp(-0.5 * ((nu - numax_fit) / sigma) ** 2)

def _build_func_real(granulation, params):
    @jax.jit
    def func_real(nu, eta, numax_fit, W, Posc, sigma, a2, b2, **theta):
        mod = granulation(nu, **{p: theta[p] for p in params})
        osc = oscillation_envelope(nu, numax_fit, Posc, sigma)
        act = activity(nu, a2, b2)
        return eta**2 * (mod + osc + act) + W
    return func_real


def _build_func_back(granulation, params):
    @jax.jit
    def func_back(nu, eta, W, a2, b2, **theta):
        mod = granulation(nu, **{p: theta[p] for p in params})
        act = activity(nu, a2, b2)
        return eta**2 * (mod + act) + W
    return func_back


def harvey_component_profile(nu, amplitude, charfreq, exponent, eta):
    """Single Harvey-like component (apodised activity form for exponent 2)."""
    if exponent == 2:
        return eta**2 * (XI_ACT * (amplitude**2 / charfreq)
                         / (1 + (nu / charfreq) ** exponent))
    return eta**2 * (amplitude**2 / charfreq) / (1 + (nu / charfreq) ** exponent)


def amp_charfreq_exponent_triples(model, param_dict):
    """(amp, charfreq, exponent) value triples for each Harvey amplitude
    component, following the canonical pairing a/b/l, c/d/k, e/f/m."""
    _pairs = {"a": ("b", "l"), "c": ("d", "k"), "e": ("f", "m")}
    triples = []
    for amp in model.amp_components:
        cf_key, exp_key = _pairs[amp]
        if cf_key in param_dict and exp_key in param_dict:
            triples.append((
                float(param_dict[amp]),
                float(param_dict[cf_key]),
                float(param_dict[exp_key]),
            ))
    return triples


@dataclass(frozen=True)
class BackgroundModel:
    """Definition of one granulation background model.

    Hooks taking `fit` receive a FitCase (or any object with the same
    attributes: numax, nyquist, corr_inference, fitresults, ...).
    """

    name: str                       # canonical letter, e.g. 'H'
    aliases: tuple                  # descriptive names, e.g. ('harvey2',)
    description: str

    params: tuple                   # granulation parameters
    log_params: frozenset           # subset fitted in log10 space
    labels: dict                    # LaTeX labels

    kallinger_coeffs: dict          #Prior coefficients from Kallinger et al. 2014

    inits: Callable                 # dict of initial guesses
    specific_priors: Callable       # dict of model-specific priors
    ordering_constraint: Callable   
    norm_factors: Callable          
    amp_components: tuple           
    corr_computed: tuple            # of 'a','b','d': computed from scaling in corr mode

    # granulation(nu, <params>) returns the granulation power only. 
    # func_real and func_back are built from it plus the common terms (white noise, activity, oscillation envelope)
    granulation: Callable | None = None
    func_real: Callable | None = None   # jax model incl. oscillation envelope
    func_back: Callable | None = None   # jax model, background only

    has_radius_relation: bool = True #None if the model has no granulation-radius relation.

    transform_observables: Callable | None = None

    plot_components: Callable | None = None

    def __post_init__(self):
        if self.granulation is None and (self.func_real is None or self.func_back is None):
            raise ValueError(f"Model '{self.name}': give `granulation`, or both "
                             "`func_real` and `func_back`.")
        if self.func_real is None:
            object.__setattr__(self, "func_real", _build_func_real(self.granulation, self.params))
        if self.func_back is None:
            object.__setattr__(self, "func_back", _build_func_back(self.granulation, self.params))

    @property
    def n_components(self):
        return len(self.amp_components)

    def draw_pds_components(self, ax, freq, eta, params, power_max):
        """Draw this model's granulation components on a PDS axis.

        `params` holds physical median values keyed by parameter name.
        Returns a list of power levels (component floors) that the plot's
        lower y-limit should accommodate. Override per model by setting
        `plot_components`; the default draws one dashed profile per Harvey
        amplitude component.
        """
        if self.plot_components is not None:
            return self.plot_components(ax, freq, eta, params, power_max)
        levels = []
        for i, (amp, cf, exp) in enumerate(amp_charfreq_exponent_triples(self, params)):
            ax.plot(freq, harvey_component_profile(freq, amp, cf, exp, eta),
                    "g", linestyle="dashed", linewidth=1,
                    label="Individual components" if i == 0 else None,
                    rasterized=True)
            levels.append(amp**2 / cf)
        return levels

    def prior_centers(self, numax):
        """Model-neutral linear-scale centers for a, b, c, d from the
        Kallinger 2014 scaling laws."""
        return {
            p: 10 ** (k + np.log10(numax) * e)
            for p, (k, e) in self.kallinger_coeffs.items()
        }

    def configure_fit_parameters(self, fit):
        """Set fit.fitparams, fit.logPars, fit.paramlabels on a FitCase,
        applying the pulsation-model and correlated-inference adjustments.
        """
        fitparams = list(self.params) + list(COMMON_PARAMS)
        logPars = set(self.log_params)
        labels = {**self.labels, **{p: COMMON_LABELS[p] for p in COMMON_PARAMS}}

        # numax is a free parameter unless held fixed (default for simulations)
        if fit.data_format == "STAR":
            if not fit.fix_numax:
                fitparams.append("numax_fit")
                labels["numax_fit"] = COMMON_LABELS["numax_fit"]
            if fit.pulsmod == "Peakbogging":
                fitparams.append("beta")
                labels["beta"] = COMMON_LABELS["beta"]
                logPars.discard("Posc")
                fitparams[fitparams.index("Posc")] = "H"
                labels["H"] = COMMON_LABELS["H"]
                if "sigma" in fitparams:
                    fitparams.remove("sigma")
                    logPars.discard("sigma")
                    labels.pop("sigma", None)
                    fit.sigwidth = 1.5 * (
                        1 / (2 * np.sqrt(2 * np.log(2))) * (0.66 * fit.numax**0.88)
                    )

        if fit.corr_inference:
            for orig, scat in CORR_RENAMES.items():
                if orig in fitparams and orig in self.corr_computed:
                    fitparams[fitparams.index(orig)] = scat
                    labels[scat] = COMMON_LABELS[scat]
                    labels.pop(orig, None)
                    logPars.discard(orig)
                    if scat == "sigma_a":
                        logPars.add(scat)

        fit.fitparams = fitparams
        fit.logPars = logPars
        fit.paramlabels = {p: labels[p] for p in fitparams if p in labels}
        return fit
