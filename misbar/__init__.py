"""MISBAR — Minimal-Interrogation Sequential Bayesian Assay Recovery.

The designer is in ``misbar.core``. The preconditions that decide whether it
should be used at all are in ``SPEC.md`` section 2, with their operational
tests in ``experiments/``.
"""
from .core import Problem, run  # noqa: F401

__version__ = "1.0.0"
