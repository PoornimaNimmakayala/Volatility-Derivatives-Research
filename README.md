# Pricing and Hedging Volatility Index Options

MSc Financial Mathematics dissertation, King's College London (2026).

## Research question
How do jump risk and liquidity constraints jointly affect utility-indifference pricing and optimal static hedging in incomplete volatility markets?

## Methodology
- Discrete mean-reverting log-VIX model calibrated to historical opening prices (1990–April 2024).
- Analytical maturity distribution checked against 100,000 Monte Carlo paths.
- Exponential utility indifference pricing of digital options across 11 strikes, with 118 quoted vanilla contracts and bid/ask and position limits.
- Box-constrained convex optimisation using L-BFGS-B and trust-constr with an exact Hessian and Frank–Wolfe objective-gap certification.
- Bernoulli–Laplace jump extension, threshold and maximum-likelihood calibrations, Fourier inversion, and moving-block bootstrap.

## Findings reported in the dissertation
- Across 957 optimisation solves, the reported Frank–Wolfe gap was below 1e-7. This bounds numerical objective error, not market pricing error.
- At the studied additional liquidity friction level of 0.05, combined jump/friction deterioration in the objective was 5.8–9.2% smaller than the additive prediction across three calibrations.
- For each of two maximum-likelihood calibrations, all 40 propagated bootstrap draws exhibited negative interaction at every tested nonzero friction level. The bands reflect parameter uncertainty rather than model-class uncertainty.

## Public code example
`solver.py` extracts the final dissertation's optimisation routine. `demo.py` is a new AI-assisted synthetic demonstration with four hypothetical calls and digital strikes; it does not use or reproduce the original market quotes or dissertation empirical results. It was tested successfully with NumPy and SciPy.

```bash
pip install -r requirements.txt
python demo.py
```

The original dissertation notebook, full manuscript and datasets are not distributed here. Reported empirical results have not been independently rerun for this public release.

## Limitations
Historical physical-measure modelling is not risk-neutral valuation; a single option snapshot, simplified liquidity costs, symmetric jumps and sensitivity to quadrature and model specification limit generalisation. Research only, not a production pricing system.

## Numerical Demonstration

The original optimisation routine was successfully 
executed in Google Colab using synthetic option quotes.

| Strike | Buyer Price | Seller Price | Optimality Gap |
|---:|---:|---:|---:|
| 12 | 864.5339 | 886.2897 | 9.17e-09 |
| 16 | 477.1260 | 518.9968 | 1.25e-12 |
| 20 | 171.8483 | 199.5392 | 3.37e-12 |
| 24 | 47.4280 | 57.3233 | 2.38e-09 |

![Utility Indifference Pricing](indifference_pricing.png)

The demonstration illustrates strike-dependent utility
indifference prices and the separation between buyer
and seller reservation prices in incomplete markets.

All four reported optimality gaps are below 1e-8.

This demonstration uses synthetic market inputs and
does not constitute an independent reproduction of
the full empirical dissertation.
