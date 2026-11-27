"""Likelihood construction for the nested-sampling fits.

make_loglike composes the log-likelihood from the model object and the fit
flags (Gaussian envelope vs Peakbogging, correlated vs free granulation parameters).
"""

import jax
import jax.numpy as jnp
import numpy as np

from .models import get_model
from .priors import gran_a, gran_b, gran_d

LOG10 = jnp.log(10)


def unpackParams(logPars, keys, theta):
    """Cast a sample vector theta as a dict, inverting log10 where needed."""
    thetaU = {key: theta[i] if key not in logPars else jnp.exp(theta[i] * LOG10)
              for i, key in enumerate(keys)}
    return thetaU


def gamma_shape(dof):
    """Gamma shape of a binned PDS bin from its chi2 degrees of freedom.

    The mean of N independent chi2_2 bins is chi2 with dof = 2N, i.e. a Gamma
    distribution with shape N = dof/2 and mean M (Appourchaux 2003). 
    """
    return dof / 2


def log_norm(shape):
    """Normalisation N ln N - lnGamma(N) of the Gamma(shape N, mean M) density."""
    return shape * jnp.log(shape) - jax.scipy.special.gammaln(shape)


@jax.jit
def chi2_dist(P, shape, mod, term1):
    """Log-likelihood of a binned PDS: independent Gamma(shape, mean mod) bins,
    term1 = log_norm(shape) (Appourchaux 2003; Handberg & Campante 2011)."""
    term2 = (shape - 1) * jnp.log(P) - shape * jnp.log(mod)
    term3 = -shape * P / mod
    return jnp.sum(term1 + term2 + term3)


def peakbogging_dist(P, shape, mod_back, beta, term1):
    """Per-bin log-likelihoods of the background and the scaled (peak) background."""
    term2 = (shape - 1) * jnp.log(P) - shape * jnp.log(mod_back)
    term3 = -shape * P / mod_back
    background = term1 + term2 + term3

    term2peak = (shape - 1) * jnp.log(P) - shape * jnp.log(mod_back * beta)
    term3peak = -shape * P / (mod_back * beta)
    peakbog = term1 + term2peak + term3peak

    return background, peakbog


peakbogging_dist = jax.jit(peakbogging_dist, static_argnums=(1,))


def oscpeak(nu, numax, H, sigma):
    """Gaussian mixture-coefficient peak for peakbogging (sigma fixed per fit)."""
    return H * jnp.exp(-0.5 * ((nu - numax) / sigma) ** 2)


# ------------- sigmoid-weighted mixed-model likelihood (simulations) -------------
def sigmoid_func(x, numax, a=1, b=0, width_factor=0.5, slope=0.8):
    """Sigmoid weight p(nu): plateau at a below ~2 numax, falling towards b above it."""
    c = 2 * numax
    width = width_factor * numax
    y = b + (a - b) / (1 + np.exp(slope * (x - c) / width))
    return y


def mixed_static_term(P, shape, term1, bagmean, sigmoid):
    """Model-independent part of the mixed-model likelihood"""
    P = np.asarray(P, dtype=float)
    lbag = float(term1) + (shape - 1) * np.log(P) - shape * np.log(bagmean) - shape * P / bagmean
    return float(np.sum((1 - np.asarray(sigmoid, dtype=float)) * lbag))


@jax.jit
def mixed_mod_likelihood(P, shape, mod, term1, sigmoid, static_term):
    """Mixed-model likelihood of Larsen et al. (2025b):
    Each bin's model log-likelihood is weighted by the sigmoid before the sum."""
    lchi = term1 + (shape - 1) * jnp.log(P) - shape * jnp.log(mod) - shape * P / mod
    return jnp.sum(sigmoid * lchi) + static_term


# ------------------------------- loglike factory -------------------------------
def make_loglike(fit, model=None):
    """
    Build the jitted log-likelihood for one FitCase.
    """
    if model is None:
        model = get_model(fit.model)

    nu = jnp.array(fit.freq)
    power = jnp.array(fit.power)
    eta = jnp.array(fit.eta)
    shape = gamma_shape(int(fit.dof))
    term1 = log_norm(shape)
    logPars = fit.logPars
    keys = list(fit.priors.keys())

    corr_computed = set(model.corr_computed) if fit.corr_inference else set()
    fixed = {"numax_fit": float(fit.numax)} if fit.fix_numax else {}
    constraint = model.ordering_constraint

    def phys_params(thetaU):
        # In correlated mode the granulation amplitudes/timescales follow the
        # Kallinger 2014 relations at the sampled numax, times a scatter factor.
        out = dict(thetaU)
        if "a" in corr_computed:
            out["a"] = gran_a(thetaU["numax_fit"], thetaU["sigma_a"])
        if "b" in corr_computed:
            out["b"] = gran_b(thetaU["numax_fit"], thetaU["sigma_b"])
        if "d" in corr_computed:
            out["d"] = gran_d(thetaU["numax_fit"], thetaU["sigma_d"])
        return out

    if fit.pulsmod == "Peakbogging":
        func_back = model.func_back
        sigma = fit.sigwidth

        @jax.jit
        def loglike(theta):
            thetaU = {**unpackParams(logPars, keys, theta), **fixed}
            thetaP = phys_params(thetaU)
            mod_back = func_back(nu=nu, eta=eta, **thetaP)
            mod_peak = oscpeak(nu, thetaU["numax_fit"], thetaU["H"], sigma)
            Lback, Lpeak = peakbogging_dist(power, shape, mod_back, thetaU["beta"], term1)
            term_back = jnp.log1p(-mod_peak) + Lback
            term_peak = jnp.log(mod_peak) + Lpeak
            log_mix = jnp.logaddexp(term_back, term_peak)
            L = jnp.sum(log_mix)
            L += constraint(**thetaP)
            return L

    elif fit.pulsmod == "Gaussian" and fit.likelihood == "mixture":
        func_real = model.func_real
        sigmoid = jnp.array(fit.sigmoid)
        static_term = mixed_static_term(fit.power, shape, term1, fit.bagmean, fit.sigmoid)

        @jax.jit
        def loglike(theta):
            thetaU = {**unpackParams(logPars, keys, theta), **fixed}
            thetaP = phys_params(thetaU)
            mod = func_real(nu=nu, eta=eta, **thetaP)
            L = mixed_mod_likelihood(power, shape, mod, term1, sigmoid, static_term)
            L += constraint(**thetaP)
            return L

    elif fit.pulsmod == "Gaussian":
        func_real = model.func_real

        @jax.jit
        def loglike(theta):
            thetaU = {**unpackParams(logPars, keys, theta), **fixed}
            thetaP = phys_params(thetaU)
            mod = func_real(nu=nu, eta=eta, **thetaP)
            L = chi2_dist(power, shape, mod, term1)
            L += constraint(**thetaP)
            return L

    else:
        raise ValueError(f"Unknown pulsation model '{fit.pulsmod}' "
                         "(expected 'Gaussian' or 'Peakbogging').")

    return loglike
