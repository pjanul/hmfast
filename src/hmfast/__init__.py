"""
HMFast: Machine learning accelerated and differentiable halo model code.

This package provides fast, differentiable halo model calculations using JAX
and machine learning emulators for cosmological applications.
"""

__version__ = "0.2.0"
__author__ = "Patrick Janulewicz, Licong Xu, Boris Bolliet"
__email__ = "pj407@cam.ac.uk"

import os

import jax

# 64-bit by default; set JAX_ENABLE_X64 before importing hmfast to choose the precision yourself.
_x64 = jax.config.jax_enable_x64 if "JAX_ENABLE_X64" in os.environ else True
import mcfit  # noqa: E402,F401  imported first: it enables 64-bit mode on import, which the line below overrides

jax.config.update("jax_enable_x64", _x64)


from .download import data_path, download_emulators

download_emulators(emulator_set=["lcdm:v1", "ede:v3"], skip_existing=True)


from . import halos
from . import cosmology
from . import tracers


__all__ = ["cosmology", "halos", "tracers", "data_path", "download_emulators"]