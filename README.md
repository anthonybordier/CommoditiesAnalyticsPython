# Commodities Analytics Python

A comprehensive Python library for commodities derivatives pricing and risk management, reimplemented from the Cortex C++/Haskell quantitative finance platform.

## Overview

This library provides pricing models, analytics, and risk tools for commodity derivatives including forwards, swaps, options (vanilla and exotic), and structured products. It implements industry-standard stochastic models with a focus on accuracy and performance.

## Features

### Core Distributions (`core/distributions/`)

Pricing laws for option valuation:

| Distribution | Description | Key Methods |
|-------------|-------------|-------------|
| **Lognormal** | Black-Scholes/Black-76 model | `callprice`, `putprice`, `impliedvol`, `delta`, `gamma`, `vega` |
| **Normal** | Bachelier model for rates/spreads | `callprice`, `putprice`, `cdf`, `pdf` |
| **SABR** | Stochastic Alpha Beta Rho volatility | `lognormalvol`, `callprice`, smile generation |
| **Heston** | Stochastic volatility with mean reversion | `callprice` (Fourier/Lewis integration) |
| **SVI** | Stochastic Volatility Inspired parameterization | `vol`, `callprice`, arbitrage-free smile |

### Stochastic Models (`models/`)

#### Gabillon 2-Factor Model (`models/gabillon/`)

The Gabillon model captures the term structure dynamics of commodity forward curves:

```
df(t,T)/f(t,T) = sigma_L * dW_L + sigma_S * exp(-kappa*(T-t)) * dW_S
```

Features:
- **Variance/Covariance calculations** - Analytical formulas for forward price distributions
- **Samuelson effect** - Near-term contracts more volatile than deferred
- **Correlation matrix** - Multi-contract correlation structure
- **ATM volatility calibration** - Adjustment factors to match market vols

Parameters:
- `sigma_short` - Short-term volatility
- `sigma_long` - Long-term volatility
- `kappa` - Mean reversion speed
- `rho` - Factor correlation

### Curves (`core/curves/`)

#### Forward Curve
- Linear, log-linear, and exact interpolation
- Additive and multiplicative shifts for Greeks
- Pillar management and extrapolation

#### Volatility Curve
- ATM vol term structure
- Multiple interpolation schemes
- Vol shifting for vega calculations

### Pricing Engines

#### Analytic Pricing (`pricing/analytic/`)

Black-76 European option pricing:
- Call/Put prices with discounting
- Full Greeks suite (delta, gamma, vega, theta, rho)
- Implied volatility solver (Brent method)

```python
from pricing.analytic.european import black76_call, black76_delta, black76_implied_vol

# Price an ATM call
price = black76_call(strike=100, time=1.0, forward=100, vol=0.20)

# Calculate delta
delta = black76_delta(strike=100, time=1.0, forward=100, vol=0.20, is_call=True)

# Implied vol from price
iv = black76_implied_vol(price=7.97, strike=100, time=1.0, forward=100, is_call=True)
```

#### Monte Carlo Engine (`pricing/monte_carlo/`)

Flexible simulation framework:
- Pseudo-random (Mersenne Twister) and quasi-random (Sobol) sequences
- Antithetic variates for variance reduction
- Brownian bridge path construction
- Confidence intervals and convergence diagnostics

```python
from pricing.monte_carlo.engine import mc_price_european_option

result = mc_price_european_option(
    forward=100, strike=100, vol=0.20, time=1.0,
    is_call=True, n_sims=100000, seed=42
)
print(f"Price: {result.price:.4f} +/- {result.std_error:.4f}")
```

### Risk Analytics (`risk/`)

Greek calculations via bump-and-revalue:
- Delta, Gamma (forward sensitivity)
- Vega (volatility sensitivity)
- Theta (time decay)
- Customizable bump sizes

## Installation

```bash
pip install -r requirements.txt
```

### Dependencies

```
numpy>=1.24
scipy>=1.10
pandas>=2.0
numba>=0.57      # JIT compilation (optional)
pytest>=7.0      # Testing
```

## Quick Start

### Price a European Call Option

```python
from core.distributions.lognormal import lognormal, black_call

# Using the law interface
law = lognormal()
price = law.callprice(strike=100, time=1.0, forward=100, sigma=0.20)

# Or directly
price = black_call(strike=100, time=1.0, forward=100, sigma=0.20)
```

### Calculate Gabillon Model Variance

```python
from models.gabillon.gab2_c import Gab2CParams, Gab2CModel, gab2_variance

# Create model parameters
params = Gab2CParams(
    mean_rev=1.0,      # kappa
    vol_short=0.30,    # sigma_S
    vol_long=0.15,     # sigma_L
    corr=0.5           # rho
)

# Calculate variance for a 1-year forward over 6 months
var = gab2_variance(
    t_start=0.0, t_end=0.5, T=1.0,
    mean_rev=1.0, corr=0.5,
    sigma_short=0.30, sigma_long=0.15
)

# Or use the model class
model = Gab2CModel(params)
var = model.calc_variance(t_start=0.0, t_end=0.5, T=1.0)
```

### Generate SABR Smile

```python
from core.distributions.sabr import SABRLaw
import numpy as np

law = SABRLaw(alpha=0.5, beta=1.0, rho=-0.3)
F, T, sigma = 100.0, 1.0, 0.20

strikes = np.linspace(80, 120, 9)
vols = [law.lognormalvol(K, T, F, sigma) for K in strikes]
```

### Monte Carlo with Greeks

```python
from pricing.monte_carlo.engine import MCEngine, mc_price_european_option
from risk.greeks import calculate_black_greeks

# MC pricing
result = mc_price_european_option(
    forward=100, strike=100, vol=0.20, time=1.0,
    is_call=True, n_sims=50000
)

# Analytical Greeks for comparison
greeks = calculate_black_greeks(
    forward=100, strike=100, vol=0.20, time=1.0,
    is_call=True, discount_factor=0.95
)
print(f"Delta: {greeks.delta:.4f}, Vega: {greeks.vega:.4f}")
```

## Project Structure

```
CommoditiesAnalyticsPython/
├── core/
│   ├── distributions/      # Pricing laws (Lognormal, Normal, SABR, Heston, SVI)
│   ├── curves/             # Forward and volatility curves
│   ├── dates/              # Day count, calendars, schedules
│   └── math/               # Integration, root finding, optimization
├── models/
│   ├── gabillon/           # Gabillon 2-factor and N-factor models
│   └── black_scholes/      # Black-Scholes model
├── pricing/
│   ├── analytic/           # Closed-form solutions (European, Asian)
│   ├── monte_carlo/        # MC engine with variance reduction
│   ├── pde/                # Finite difference methods
│   └── copula/             # Dependency structures
├── products/
│   ├── vanilla/            # Forwards, swaps, European options
│   └── exotic/             # Barriers, accumulators, range accruals
├── calibration/            # Model and smile calibration
├── risk/                   # Greeks and scenario analysis
└── tests/                  # Pytest test suite (182 tests)
```

## Mathematical Background

### Black-76 Formula

For a European call on a forward:

```
C = DF * [F * N(d1) - K * N(d2)]
d1 = [ln(F/K) + 0.5 * sigma^2 * T] / (sigma * sqrt(T))
d2 = d1 - sigma * sqrt(T)
```

### Gabillon 2-Factor Variance

```
Var[ln(F(t,T))] = sigma_L^2 * t
                + sigma_S^2 * (1 - exp(-2*kappa*(T-t))) / (2*kappa) * (exp(2*kappa*t) - 1)
                + 2 * rho * sigma_L * sigma_S * (1 - exp(-kappa*(T-t))) / kappa * (exp(kappa*t) - 1)
```

### SABR Implied Volatility (Hagan Formula)

```
sigma_impl = alpha / ((F*K)^((1-beta)/2)) * (z/x(z)) * [1 + corrections]
```

## Testing

Run the full test suite:

```bash
pytest tests/ -v
```

182 tests covering:
- Distribution pricing and Greeks
- Gabillon variance/covariance calculations
- Curve interpolation and shifting
- Monte Carlo convergence and statistics
- Put-call parity validation

## Origin

This library is a Python reimplementation of select modules from the **Cortex** quantitative finance platform, originally developed in C++ and Haskell. Key source modules include:

- `Finance/Law/` - Pricing distributions
- `CM/CMMdl/` - Commodity models (Gabillon)
- `Finance/MC/` - Monte Carlo framework
- `CM/CMVanilla/` - Vanilla products

## License

Proprietary - Internal use only.

## Author

Reimplemented from Cortex C++/Haskell codebase.
