"""Deprecated: ``run`` moved to ``kmcpy.simulator.run``."""

import warnings

from kmcpy.simulator.kmc import run

warnings.warn("kmcpy.api moved: import run from kmcpy.simulator.", DeprecationWarning, stacklevel=2)

__all__ = ["run"]
