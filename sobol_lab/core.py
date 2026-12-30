"""Core Sobol sensitivity analysis: Saltelli sampling and index estimators.

Implements the variance-based global sensitivity method of Sobol (1993)
with the Saltelli sampling design and the estimators recommended by
Saltelli et al. (2010):

* first-order index  S_i  = mean(Y_B * (Y_ABi - Y_A)) / Var(Y)
* total-effect index ST_i = mean((Y_A - Y_ABi) ** 2) / (2 * Var(Y))
  (Jansen, 1999)
* second-order index S_ij = (mean(Y_ABi * Y_BAj) - f0**2) / Var(Y)
  - S_i - S_j

where A and B are two independent sample matrices, ABi is A with column
``i`` replaced by column ``i`` of B, and BAj is B with column ``j``
replaced by column ``j`` of A.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def _validate_bounds(bounds):
    bounds = [(float(lo), float(hi)) for lo, hi in bounds]
    if not bounds:
        raise ValueError("bounds must contain at least one (low, high) pair")
    for lo, hi in bounds:
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("bounds must be finite")
        if hi <= lo:
            raise ValueError(f"upper bound must exceed lower bound, got ({lo}, {hi})")
    return bounds


def sample_uniform(n, bounds, seed=None):
    """Return an ``n`` x ``d`` matrix of uniform samples within ``bounds``."""
    bounds = _validate_bounds(bounds)
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    return [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(n)]


@dataclass
class SaltelliDesign:
    """Sample matrices for a Sobol analysis.

    ``ab[i]`` is matrix A with column ``i`` taken from B; ``ba[i]`` is
    matrix B with column ``i`` taken from A (only built when second-order
    indices are requested).
    """

    a: list
    b: list
    ab: list
    ba: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.a)

    @property
    def d(self):
        return len(self.a[0]) if self.a else 0

    @property
    def n_evaluations(self):
        """Total model evaluations needed to fill this design."""
        return self.n * (2 + len(self.ab) + len(self.ba))


def _first_primes(count):
    primes = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % p for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def _radical_inverse(index, base):
    """Van der Corput radical-inverse function."""
    result = 0.0
    fraction = 1.0 / base
    while index:
        result += fraction * (index % base)
        index //= base
        fraction /= base
    return result


def _halton_unit_points(n, dim, rng):
    """Randomly shifted Halton points in the unit hypercube.

    A and B are drawn as the two halves of one ``2d``-dimensional Halton
    sequence, the usual quasi-Monte Carlo construction for Saltelli
    designs; the Cranley-Patterson shift (seeded) keeps runs
    reproducible while avoiding the sequence's fixed starting corner.
    """
    bases = _first_primes(dim)
    shift = [rng.random() for _ in range(dim)]
    points = []
    for i in range(1, n + 1):
        points.append([
            (_radical_inverse(i, bases[j]) + shift[j]) % 1.0 for j in range(dim)
        ])
    return points


def saltelli_design(n, bounds, seed=None, second_order=False, sampling="halton"):
    """Build a Saltelli sample design with base size ``n``.

    ``sampling`` is ``"halton"`` (quasi-Monte Carlo, default; much lower
    estimator variance) or ``"random"`` (plain Monte Carlo).

    The total number of model evaluations is ``n * (d + 2)``, or
    ``n * (2d + 2)`` when ``second_order`` is true.
    """
    bounds = _validate_bounds(bounds)
    if n <= 0:
        raise ValueError("n must be positive")
    if sampling not in ("halton", "random"):
        raise ValueError(f"sampling must be 'halton' or 'random', got {sampling!r}")
    rng = random.Random(seed)
    d = len(bounds)
    if sampling == "halton":
        unit = _halton_unit_points(n, 2 * d, rng)
        a = [[lo + u * (hi - lo) for u, (lo, hi) in zip(row[:d], bounds)]
             for row in unit]
        b = [[lo + u * (hi - lo) for u, (lo, hi) in zip(row[d:], bounds)]
             for row in unit]
    else:
        a = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(n)]
        b = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(n)]
    ab = []
    for i in range(d):
        mat = [row[:] for row in a]
        for r in range(n):
            mat[r][i] = b[r][i]
        ab.append(mat)
    ba = []
    if second_order:
        for i in range(d):
            mat = [row[:] for row in b]
            for r in range(n):
                mat[r][i] = a[r][i]
            ba.append(mat)
    return SaltelliDesign(a=a, b=b, ab=ab, ba=ba)


def evaluate(model, matrix):
    """Evaluate ``model`` (callable taking a list of floats) on each row."""
    return [float(model(row)) for row in matrix]


def _mean(xs):
    return sum(xs) / len(xs)


def _variance_pair(ya, yb):
    """Variance of the pooled A/B outputs (sample variance, ddof=1)."""
    pooled = ya + yb
    m = _mean(pooled)
    return sum((y - m) ** 2 for y in pooled) / (len(pooled) - 1)


def _indices_from_outputs(ya, yb, yab, yba=None):
    n = len(ya)
    d = len(yab)
    var = _variance_pair(ya, yb)
    if var <= 0:
        raise ValueError("model output variance is zero; indices are undefined")
    f0 = _mean(ya + yb)
    s1 = []
    st = []
    for i in range(d):
        s1.append(_mean([yb[r] * (yab[i][r] - ya[r]) for r in range(n)]) / var)
        st.append(_mean([(ya[r] - yab[i][r]) ** 2 for r in range(n)]) / (2.0 * var))
    s2 = None
    if yba:
        s2 = [[0.0] * d for _ in range(d)]
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                cross = _mean([yab[i][r] * yba[j][r] for r in range(n)])
                s2[i][j] = (cross - f0 * f0) / var - s1[i] - s1[j]
    return {"s1": s1, "st": st, "s2": s2, "variance": var, "mean": f0}


@dataclass
class SobolResult:
    """Estimated Sobol indices with optional bootstrap confidence intervals."""

    s1: list
    st: list
    s2: list | None
    variance: float
    mean: float
    n: int
    n_evaluations: int
    s1_ci: list | None = None  # list of (low, high) per parameter
    st_ci: list | None = None

    def ranking(self):
        """Parameter indices sorted by total-effect index, descending."""
        return sorted(range(len(self.st)), key=lambda i: self.st[i], reverse=True)

    def to_dict(self, names=None):
        d = len(self.s1)
        names = names or [f"x{i + 1}" for i in range(d)]
        out = {
            "n": self.n,
            "n_evaluations": self.n_evaluations,
            "mean": self.mean,
            "variance": self.variance,
            "parameters": [
                {
                    "name": names[i],
                    "s1": self.s1[i],
                    "st": self.st[i],
                    **({"s1_ci": list(self.s1_ci[i])} if self.s1_ci else {}),
                    **({"st_ci": list(self.st_ci[i])} if self.st_ci else {}),
                }
                for i in range(d)
            ],
        }
        if self.s2 is not None:
            out["s2"] = {
                f"{names[i]}:{names[j]}": self.s2[i][j]
                for i in range(d)
                for j in range(i + 1, d)
            }
        return out


def _percentile(sorted_xs, q):
    if not sorted_xs:
        raise ValueError("percentile of empty sequence")
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1 - frac) + sorted_xs[hi] * frac


def sobol_analyze(model, bounds, n=4096, seed=None, second_order=False,
                  bootstrap=0, confidence=0.95, sampling="halton"):
    """Run a full Sobol analysis of ``model`` over ``bounds``.

    Parameters
    ----------
    model : callable
        Takes a list of ``d`` floats, returns a float.
    bounds : sequence of (low, high)
        Input ranges; inputs are assumed independent and uniform.
    n : int
        Base sample size. Total evaluations are ``n * (d + 2)``
        (``n * (2d + 2)`` with ``second_order=True``).
    seed : int, optional
        Seed for reproducible sampling and bootstrap resampling.
    bootstrap : int
        Number of bootstrap resamples for confidence intervals (0 = off).
    confidence : float
        Confidence level for the bootstrap intervals, in (0, 1).
    """
    bounds = _validate_bounds(bounds)
    if n < 8:
        raise ValueError("n must be at least 8 for meaningful estimates")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    if bootstrap < 0:
        raise ValueError("bootstrap must be >= 0")

    design = saltelli_design(n, bounds, seed=seed, second_order=second_order,
                             sampling=sampling)
    ya = evaluate(model, design.a)
    yb = evaluate(model, design.b)
    yab = [evaluate(model, mat) for mat in design.ab]
    yba = [evaluate(model, mat) for mat in design.ba] if design.ba else None

    est = _indices_from_outputs(ya, yb, yab, yba)
    d = len(bounds)
    s1_ci = st_ci = None
    if bootstrap:
        rng = random.Random(None if seed is None else seed + 1)
        s1_samples = [[] for _ in range(d)]
        st_samples = [[] for _ in range(d)]
        for _ in range(bootstrap):
            idx = [rng.randrange(n) for _ in range(n)]
            try:
                boot = _indices_from_outputs(
                    [ya[r] for r in idx],
                    [yb[r] for r in idx],
                    [[yab[i][r] for r in idx] for i in range(d)],
                )
            except ValueError:
                continue
            for i in range(d):
                s1_samples[i].append(boot["s1"][i])
                st_samples[i].append(boot["st"][i])
        alpha = (1.0 - confidence) / 2.0
        s1_ci = [
            (_percentile(sorted(s), alpha), _percentile(sorted(s), 1 - alpha))
            for s in s1_samples
        ]
        st_ci = [
            (_percentile(sorted(s), alpha), _percentile(sorted(s), 1 - alpha))
            for s in st_samples
        ]

    return SobolResult(
        s1=est["s1"],
        st=est["st"],
        s2=est["s2"],
        variance=est["variance"],
        mean=est["mean"],
        n=n,
        n_evaluations=design.n_evaluations,
        s1_ci=s1_ci,
        st_ci=st_ci,
    )
