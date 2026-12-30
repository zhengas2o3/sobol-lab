"""Benchmark models with analytically known Sobol indices.

These are the standard test functions used to validate sensitivity
analysis implementations:

* **Ishigami** (Ishigami & Homma, 1990): strongly nonlinear, x3 acts
  only through its interaction with x1.
* **Linear**: additive, so S1 == ST and indices are proportional to the
  squared coefficients.
* **Sobol g-function** (Sobol, 1993): product form; the ``a`` parameters
  dial each input's importance from dominant (a=0) to negligible.
"""

from __future__ import annotations

import math


class Ishigami:
    """f(x) = sin(x1) + a*sin(x2)^2 + b*x3^4*sin(x1), x_i ~ U(-pi, pi)."""

    name = "ishigami"
    names = ["x1", "x2", "x3"]
    bounds = [(-math.pi, math.pi)] * 3

    def __init__(self, a=7.0, b=0.1):
        self.a = a
        self.b = b

    def __call__(self, x):
        return math.sin(x[0]) + self.a * math.sin(x[1]) ** 2 + self.b * x[2] ** 4 * math.sin(x[0])

    def analytic(self):
        """Exact indices for a=7, b=0.1 (closed forms from the literature)."""
        a, b = self.a, self.b
        # Variance components (Saltelli et al., 2010, appendix).
        d1 = 0.5 * (1 + b * math.pi**4 / 5) ** 2
        d2 = a * a / 8
        d13 = b * b * math.pi**8 * (1 / 18 - 1 / 50)
        total = d1 + d2 + d13
        return {
            "s1": [d1 / total, d2 / total, 0.0],
            "st": [(d1 + d13) / total, d2 / total, d13 / total],
            "s2": {(0, 2): d13 / total},
            "variance": total,
        }


class Linear:
    """f(x) = sum(c_i * x_i), x_i ~ U(0, 1). Additive: S1 == ST."""

    name = "linear"

    def __init__(self, coeffs=(3.0, 2.0, 1.0, 0.5)):
        if not coeffs:
            raise ValueError("coeffs must not be empty")
        self.coeffs = [float(c) for c in coeffs]
        self.names = [f"x{i + 1}" for i in range(len(coeffs))]
        self.bounds = [(0.0, 1.0)] * len(coeffs)

    def __call__(self, x):
        return sum(c * v for c, v in zip(self.coeffs, x))

    def analytic(self):
        parts = [c * c for c in self.coeffs]
        total = sum(parts)
        s1 = [p / total for p in parts]
        return {"s1": s1, "st": list(s1), "s2": {}, "variance": total / 12.0}


class GFunction:
    """Sobol g-function: prod(|4x_i - 2| + a_i) / (1 + a_i), x_i ~ U(0, 1)."""

    name = "g-function"
    DEFAULT_A = (0.0, 1.0, 4.5, 9.0, 99.0, 99.0, 99.0, 99.0)

    def __init__(self, a=None):
        self.a = [float(v) for v in (a if a is not None else self.DEFAULT_A)]
        if any(v < 0 for v in self.a):
            raise ValueError("g-function a parameters must be >= 0")
        self.names = [f"x{i + 1}" for i in range(len(self.a))]
        self.bounds = [(0.0, 1.0)] * len(self.a)

    def __call__(self, x):
        out = 1.0
        for v, ai in zip(x, self.a):
            out *= (abs(4.0 * v - 2.0) + ai) / (1.0 + ai)
        return out

    def analytic(self):
        d_i = [1.0 / (3.0 * (1.0 + ai) ** 2) for ai in self.a]
        total = 1.0
        for v in d_i:
            total *= 1.0 + v
        total -= 1.0
        s1 = [v / total for v in d_i]
        st = []
        for i, v in enumerate(d_i):
            prod = 1.0
            for j, w in enumerate(d_i):
                if j != i:
                    prod *= 1.0 + w
            st.append(v * prod / total)
        return {"s1": s1, "st": st, "s2": {}, "variance": total}


MODELS = {
    "ishigami": Ishigami,
    "linear": Linear,
    "g": GFunction,
    "g-function": GFunction,
}


def get_model(name):
    try:
        return MODELS[name]()
    except KeyError:
        raise ValueError(
            f"unknown model {name!r}; choose from {sorted(set(MODELS))}"
        ) from None
