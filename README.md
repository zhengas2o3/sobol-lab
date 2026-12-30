# sobol-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)](#installation)

Variance-based global sensitivity analysis (Sobol indices) in pure Python —
no third-party dependencies.

Given a model `y = f(x)` with independent uniform inputs, sobol-lab answers
*which inputs drive the output variance, and how much of that is interaction
between inputs?* It implements the Saltelli sampling design with
quasi-Monte Carlo (randomly shifted Halton) points and the estimators
recommended by Saltelli et al. (2010):

- **First-order index** `S_i` — variance explained by input `i` alone
- **Total-effect index** `ST_i` — variance explained by `i` including all
  its interactions (Jansen estimator); `ST_i - S_i` is the interaction share
- **Second-order index** `S_ij` — pairwise interaction of `i` and `j`
- Optional bootstrap confidence intervals

Three benchmark models with **analytically known indices** are included so
estimates can be checked against ground truth: the Ishigami function, an
additive linear model, and the Sobol g-function.

## Features

- Saltelli design: `N(d + 2)` model evaluations, or `N(2d + 2)` with
  second-order indices
- Halton low-discrepancy sampling by default (far lower estimator variance
  than plain Monte Carlo at the same `N`); `--sampling random` for classic
  Monte Carlo
- Seeded and fully reproducible
- Bootstrap confidence intervals for `S_i` and `ST_i`
- Library API for your own model function, plus a CLI for the benchmarks
- Convergence report: estimation error vs. sample size against exact values
- `--json` output on every subcommand

## Installation

Requires Python 3.10+. No dependencies.

```bash
git clone https://github.com/zhengas2o3/sobol-lab.git
cd sobol-lab
pip install .          # optional; or just run python3 -m sobol_lab ...
```

## Quickstart

```bash
python3 -m sobol_lab demo
```

```
Sobol sensitivity analysis of the Ishigami function
f(x) = sin(x1) + 7*sin(x2)^2 + 0.1*x3^4*sin(x1),  x_i ~ U(-pi, pi)
Note: x3 has no first-order effect; it acts only via x1 x x3.

model=ishigami  N=4096  evaluations=32768
output mean=3.4991  variance=13.8354

param          S1       ST  S1 95% CI           ST 95% CI            S1 exact ST exact
x1         0.3197   0.5536  [ 0.2812,  0.3563]  [ 0.5154,  0.5967]    0.3139   0.5576
x2         0.4454   0.4436  [ 0.4042,  0.4882]  [ 0.4253,  0.4620]    0.4424   0.4424
x3         0.0084   0.2434  [-0.0271,  0.0367]  [ 0.2287,  0.2568]    0.0000   0.2437

total-effect ranking:
  x1       #################------------- 0.5536
  x2       #############----------------- 0.4436
  x3       #######----------------------- 0.2434

second-order indices (S_ij):
  x1 x x3       0.2311
  x2 x x3      -0.0082
  x1 x x2      -0.0101
```

The classic Ishigami lesson is visible at a glance: `x3` looks irrelevant
from its first-order index (`S1 ≈ 0`) but matters through its interaction
with `x1` (`ST ≈ 0.24`, `S13 ≈ 0.23`). Screening on `S1` alone would
wrongly fix it.

Other subcommands:

```bash
python3 -m sobol_lab analyze --model g --n 4096        # Sobol g-function (8 inputs)
python3 -m sobol_lab analyze --model linear --json     # machine-readable output
python3 -m sobol_lab models                            # benchmarks + exact indices
python3 -m sobol_lab convergence                       # error vs N, against exact values
```

### Library use

```python
from sobol_lab import sobol_analyze

def model(x):
    return x[0] ** 2 + 2 * x[1] + x[0] * x[2]

result = sobol_analyze(model, bounds=[(0, 1), (0, 1), (0, 1)],
                       n=4096, seed=42, second_order=True, bootstrap=200)
print(result.s1)        # first-order indices
print(result.st)        # total-effect indices
print(result.ranking()) # parameter indices by total effect
```

## How it works

Two independent sample matrices `A` and `B` are drawn (as halves of one
`2d`-dimensional Halton sequence). For each input `i`, `ABi` is `A` with
column `i` replaced from `B` (and `BAi` symmetrically for second order).
With `Y_A`, `Y_B`, `Y_ABi` the corresponding model outputs:

```
S_i  = mean(Y_B * (Y_ABi - Y_A)) / Var(Y)        (Saltelli et al., 2010)
ST_i = mean((Y_A - Y_ABi)^2) / (2 * Var(Y))      (Jansen, 1999)
S_ij = (mean(Y_ABi * Y_BAj) - f0^2) / Var(Y) - S_i - S_j
```

Small negative estimates for truly-zero indices are normal Monte Carlo
noise, not a bug. Bootstrap intervals resample design rows; with Halton
points they are conservative (they ignore the quasi-Monte Carlo variance
reduction), so treat them as an upper bound on uncertainty.

Assumptions: inputs are independent and uniform over their bounds. For
other distributions, transform inside your model function (inverse CDF).

## Project structure

```
sobol_lab/
  core.py     Saltelli design, Halton sampling, estimators, bootstrap
  models.py   Ishigami / linear / g-function benchmarks with exact indices
  cli.py      demo / analyze / models / convergence subcommands
tests/
  test_sobol.py
```

## Roadmap

- [ ] Morris elementary-effects screening as a cheap pre-filter
- [ ] Correlated-input handling via conditional sampling notes/examples
- [ ] FAST / eFAST estimator for comparison
- [ ] Grouped-input indices

## References

- Sobol, I. M. (1993). Sensitivity estimates for nonlinear mathematical
  models. *Mathematical Modelling and Computational Experiments*, 1(4).
- Saltelli, A., et al. (2010). Variance based sensitivity analysis of model
  output. Design and estimator for the total sensitivity index.
  *Computer Physics Communications*, 181(2), 259–270.
- Jansen, M. J. W. (1999). Analysis of variance designs for model output.
  *Computer Physics Communications*, 117(1–2), 35–43.
- Ishigami, T., & Homma, T. (1990). An importance quantification technique
  in uncertainty analysis for computer models. *Proc. ISUMA '90*.

## License

MIT — see [LICENSE](LICENSE).
