"""sobol-lab: variance-based global sensitivity analysis in pure Python."""

from .core import SaltelliDesign, SobolResult, saltelli_design, sample_uniform, sobol_analyze
from .models import GFunction, Ishigami, Linear, get_model

__version__ = "0.1.0"

__all__ = [
    "GFunction",
    "Ishigami",
    "Linear",
    "SaltelliDesign",
    "SobolResult",
    "get_model",
    "saltelli_design",
    "sample_uniform",
    "sobol_analyze",
]
