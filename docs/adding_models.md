# Adding a background model

A background model is one `BackgroundModel` definition, registered with
`register_model`. You provide the granulation part of the model and say how its
parameters are fitted. Granalyse adds the terms shared by all models (white
noise, activity and the oscillation envelope) and handles the sampling,
results and figures automatically.

The steps below build model F of Kallinger et al. (2014), the standard
background model used by the community: two Harvey-like components with exponents of the 
characteristic frequencies fixed at 4. 

All the code snippets per step below can form one Python file, e.g. `model_f.py`.

## 1. Granulation function

The function returns the granulation power [ppm²/µHz] at the frequencies `nu`
[µHz]. The arguments after `nu` are the model's parameters.

```python
EXPONENT = 4.0  

def granulation_F(nu, a, b, c, d):
    p1 = (a**2 / b) / (1 + (nu / b) ** EXPONENT)
    p2 = (c**2 / d) / (1 + (nu / d) ** EXPONENT)
    return p1 + p2
```

- Granalyse builds the full model η²(granulation + activity + envelope) + W
  from it, where η is the apodisation and W the white noise.
- The function is compiled with JAX, so use `jax.numpy` for functions such as `exp`.
- Name amplitudes [ppm] `a, c, e`, their characteristic frequencies [µHz]
  `b, d, f`, and any fitted exponents `l, k, m`. Parts of the pipeline (step 4 and 7) rely on these names. 

## 2. Parameters

- `params`: the parameter names, as in the function's arguments. This order is
  used in the result tables and figures.
- `log_params`: the parameters sampled in log10, suited to positive quantities
  that span orders of magnitude. F samples all four in log10.
- `labels`: a LaTeX label for each parameter, used in the figures.

The common parameters (`W`, `Posc`, `sigma`, `a2`, `b2`, `numax_fit`, and
Peakbogging's `H` and `beta`) are added automatically, with their priors.

## 3. Initial estimates and priors

- `inits(numax)` returns an initial estimate for each parameter
- `specific_priors(fit)` returns a prior for each of the model's parameters,
  built from `granalyse.distributions`.  For parameters in `log_params`, the prior is on the log10 value.
- `fit` holds the star's settings, such as `fit.numax`, `fit.nyquist` and `fit.corr_inference`.
- `kallinger_coeffs` stores the scaling-relation coefficients behind the estimates.


```python
import numpy as np
from granalyse import distributions as dist

# (k, e) per parameter: log10(p) = k + e * log10(numax)
K14 = {
    "a": (np.log10(3382), -0.609),
    "b": (np.log10(0.317), 0.970),
    "c": (3.477, -0.609),
    "d": (np.log10(0.948), 0.992),
}

def scaling_log10(p, numax):
    k, e = K14[p]
    return k + np.log10(numax) * e

def inits_F(numax):
    return {p: float(10 ** scaling_log10(p, numax)) for p in K14}

def priors_F(fit):
    # In correlated inference, a, b and d follow from numax instead (step 4)
    fitted = ("c",) if fit.corr_inference else ("a", "b", "c", "d")
    return {p: dist.normal(loc=scaling_log10(p, fit.numax), scale=0.1) for p in fitted}
```

## 4. Correlated inference

In correlated inference (the default), the parameters in `corr_computed` are
not fitted directly. Each is set to its Kallinger et al. (2014) relation at the
sampled $\nu_\mathrm{max}$, times a fitted scatter factor (`sigma_a`, `sigma_b`, `sigma_d`)
whose prior Granalyse provides.

- Only `a`, `b` and `d` can be listed, as these relations are built into
  `granalyse.priors.KALLINGER14`.

F lists all three, so in correlated inference only `c` needs a prior in step 3.

## 5. Ordering constraint

The priors guide the model components to describe their respective regions of the spectrum. 
For complex datasets the framework may struggle, so an `ordering_constraint` is added, 
preventing components from swapping and relocating from their intended regime.  

```python
import jax
import jax.numpy as jnp

@jax.jit
def ordering_F(a, b, c, d, **kwargs):
    ok = jnp.logical_and(a**2 / b > c**2 / d, d > b)
    return jnp.where(ok, 0.0, -jnp.inf)
```

## 6. Amplitude normalisation

Granalyse normalises each amplitude, a_norm = a/√ξ, and
combines them in quadrature into the total granulation amplitude `a_gran`.

- `amp_components`: the amplitude parameters, `("a", "c")` for F.
- `norm_factors(fit)` returns ξ for each amplitude. For a Harvey-like component
  with exponent n, the function `xi_analytic(n)` provides ξ (Karoff et al. 2013).

```python
from granalyse.models.base import xi_analytic

def norm_F(fit):
    xi = xi_analytic(EXPONENT)
    return {"a": xi, "c": xi}
```

## 7. Component plot

The PDS figure shows each granulation component. By default, each amplitude
is drawn with its characteristic frequency and fitted exponent.
F has no fitted exponents, so it must draw its components manually.

`plot_components` receives the axis, the frequencies, the apodisation η, the
posterior medians (`params`, linear scale) and the maximum power. It returns
the low-frequency level of each component, used to set the y-axis range.

```python
from granalyse.models.base import harvey_component_profile

def plot_components_F(ax, freq, eta, params, power_max):
    levels = []
    for i, (amp, charfreq) in enumerate((("a", "b"), ("c", "d"))):
        a, b = float(params[amp]), float(params[charfreq])
        ax.plot(freq, harvey_component_profile(freq, a, b, EXPONENT, eta),
                "g", linestyle="dashed", linewidth=1,
                label="Individual components" if i == 0 else None)
        levels.append(a**2 / b)
    return levels
```

## 8. Define and register
Radius inference needs a granulation–radius relation calibrated for the model, 
which F does not have, so `has_radius_relation=False`.

```python
from granalyse import BackgroundModel, register_model

MODEL_F = BackgroundModel(
    name="F",
    aliases=("harvey2fixed",),
    description="Two Harvey-like components with exponents fixed at 4 (Kallinger et al. 2014)",
    granulation=granulation_F,                                    # step 1
    params=("a", "b", "c", "d"),                                  # step 2
    log_params=frozenset({"a", "b", "c", "d"}),
    labels={"a": r"$a$ [ppm]", "b": r"$b$ [$\mu$Hz]",
            "c": r"$c$ [ppm]", "d": r"$d$ [$\mu$Hz]"},
    inits=inits_F,                                                # step 3
    specific_priors=priors_F,
    kallinger_coeffs=K14,
    corr_computed=("a", "b", "d"),                                # step 4
    ordering_constraint=ordering_F,                               # step 5
    amp_components=("a", "c"),                                    # step 6
    norm_factors=norm_F,
    plot_components=plot_components_F,                            # step 7
    has_radius_relation=False,
)

register_model(MODEL_F)
```

## Running it

A registered model exists only in the Python session that registers it, so
`granalyse run` cannot use it. Import the definition and run the pipeline from
Python, with the model listed in the config by name or alias (`models: [F, H]`):

```python
import model_f  # registers model F

from granalyse.config import load_config
from granalyse.pipeline import run_pipeline

run_pipeline(load_config("config.yaml"))
```
