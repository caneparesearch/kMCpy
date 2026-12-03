"""Transport coefficients from displacements, and estimators with error bars.

The functions take plain numbers (units in brackets) and work for any
source of displacements:

- ``jump_diffusivity(total_displacement_squared, time, n_ions, dimension)``
  [Angstrom^2, s] -> cm^2/s, from the displacement of all ions together,
  R = sum_i r_i;
- ``tracer_diffusivity(squared_displacement_sum, time, n_ions, dimension)``
  [Angstrom^2, s] -> cm^2/s, from sum_i |r_i|^2;
- ``conductivity(jump_diffusivity, n_ions, volume, charge, temperature)``
  [cm^2/s, -, Angstrom^3, |e|, K] -> mS/cm (Nernst-Einstein);
- ``correlation_factor(squared_displacement_sum, squared_hop_sum)``:
  sum_i |r_i|^2 / sum_i sum_k |d_ik|^2.

One run gives one sample of |R|^2, whose relative spread is about
sqrt(2/d) (82 % in 3D) however long the run, so a single value of the jump
diffusivity, conductivity or Haven ratio is uncertain by tens of percent.
An *estimator* turns what a run recorded into values with errors
(``TransportEstimate``):

- ``"blocks"`` (default): the production run is cut into ``n_blocks``
  blocks of equal passes; every block contributes its own displacements
  (|dR_b|^2, sum_i |dr_ib|^2, the squared hop lengths) and duration dt_b.
  Values are ratios of sums over blocks, e.g.
  D_jump = sum_b |dR_b|^2 / (2 d N sum_b dt_b), and errors are jackknife
  errors over blocks (NaN with fewer than 2 blocks). A block must be long
  enough for the ions to forget their start (many hops per ion), so prefer
  long runs to many blocks.
- ``"start"``: the values from the start of production to the end (the
  last row of ``Results.series``), without errors.

``register_transport_estimator`` adds an estimator: a function of the
``Results`` that returns a ``TransportEstimate``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Callable, Mapping

import numpy as np

from kmcpy.units import (
    ANGSTROM_SQUARED_TO_CM_SQUARED,
    BOLTZMANN_CONSTANT_MEV_PER_K,
    CONDUCTIVITY_MS_PER_CM_FACTOR,
)

if TYPE_CHECKING:
    from kmcpy.simulator.results import Results

TRANSPORT_QUANTITIES = (
    "jump_diffusivity",
    "tracer_diffusivity",
    "conductivity",
    "havens_ratio",
    "correlation_factor",
)

# What each block of a run records (``Results.blocks``), with units.
BLOCK_FIELDS = {
    "start_step": "",
    "end_step": "",
    "start_time": "s",
    "end_time": "s",
    "total_displacement_x": "Angstrom",
    "total_displacement_y": "Angstrom",
    "total_displacement_z": "Angstrom",
    "squared_displacement_sum": "Angstrom^2",
    "squared_hop_sum": "Angstrom^2",
}


def jump_diffusivity(total_displacement_squared, time, n_ions: int, dimension: int = 3):
    """|R|^2 / (2 d N t) in cm^2/s, with R = sum_i r_i in Angstrom and t in s; NaN for t <= 0."""
    time = np.asarray(time, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.asarray(total_displacement_squared, dtype=float) / (2 * dimension * n_ions * time)
    return _scalar(np.where(time > 0, value * ANGSTROM_SQUARED_TO_CM_SQUARED, np.nan))


def tracer_diffusivity(squared_displacement_sum, time, n_ions: int, dimension: int = 3):
    """sum_i |r_i|^2 / (2 d N t) in cm^2/s (Angstrom^2, s); NaN for t <= 0."""
    return jump_diffusivity(squared_displacement_sum, time, n_ions, dimension)


def conductivity(jump_diffusivity, n_ions: int, volume: float, charge: float, temperature: float):
    """Nernst-Einstein conductivity in mS/cm: D_jump (cm^2/s) N/V (Angstrom^3) q^2 / (k_B T)."""
    factor = (n_ions / volume) * charge**2 / (BOLTZMANN_CONSTANT_MEV_PER_K * temperature)
    return _scalar(np.asarray(jump_diffusivity, dtype=float) * factor * CONDUCTIVITY_MS_PER_CM_FACTOR)


def havens_ratio(tracer_diffusivity, jump_diffusivity):
    """D_tracer / D_jump; NaN when D_jump is 0."""
    return _ratio(tracer_diffusivity, jump_diffusivity)


def correlation_factor(squared_displacement_sum, squared_hop_sum):
    """sum_i |r_i|^2 / sum_i sum_k |d_ik|^2 (both Angstrom^2); NaN before the first hop."""
    return _ratio(squared_displacement_sum, squared_hop_sum)


def _ratio(numerator, denominator):
    denominator = np.asarray(denominator, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.asarray(numerator, dtype=float) / denominator
    return _scalar(np.where(denominator != 0, value, np.nan))


def _scalar(value):
    value = np.asarray(value)
    return float(value) if value.ndim == 0 else value


@dataclass(frozen=True)
class TransportSystem:
    """What turns displacements into transport coefficients for one simulation.

    ``n_ions`` mobile ions of charge ``charge`` (|e|) in a cell of ``volume``
    (Angstrom^3) at ``temperature`` (K), moving in ``dimension`` dimensions.
    """

    n_ions: int
    volume: float
    charge: float
    temperature: float
    dimension: int = 3

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "TransportSystem":
        return cls(
            n_ions=int(data["n_ions"]),
            volume=float(data["volume"]),
            charge=float(data["charge"]),
            temperature=float(data["temperature"]),
            dimension=int(data.get("dimension", 3)),
        )

    def coefficients(self, total_displacement_squared, squared_displacement_sum, squared_hop_sum, time) -> dict:
        """The five transport quantities from summed displacements over ``time`` (arrays work too)."""
        jump = jump_diffusivity(total_displacement_squared, time, self.n_ions, self.dimension)
        tracer = tracer_diffusivity(squared_displacement_sum, time, self.n_ions, self.dimension)
        return {
            "jump_diffusivity": jump,
            "tracer_diffusivity": tracer,
            "conductivity": conductivity(jump, self.n_ions, self.volume, self.charge, self.temperature),
            "havens_ratio": havens_ratio(tracer, jump),
            "correlation_factor": correlation_factor(squared_displacement_sum, squared_hop_sum),
        }


@dataclass(frozen=True)
class TransportEstimate:
    """Transport coefficients with errors (one standard error; NaN if unknown).

    Units: diffusivities cm^2/s, conductivity mS/cm; the Haven ratio and the
    correlation factor are dimensionless. ``samples`` is the number of
    independent pieces the errors come from (blocks, or runs).
    """

    estimator: str
    jump_diffusivity: float
    jump_diffusivity_error: float
    tracer_diffusivity: float
    tracer_diffusivity_error: float
    conductivity: float
    conductivity_error: float
    havens_ratio: float
    havens_ratio_error: float
    correlation_factor: float
    correlation_factor_error: float
    samples: int

    def as_dict(self) -> dict:
        return asdict(self)

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{name}={getattr(self, name):.4g} +/- {getattr(self, name + '_error'):.2g}" for name in TRANSPORT_QUANTITIES
        )
        return f"TransportEstimate({self.estimator!r}, {parts}, samples={self.samples})"


def estimate_from_sums(
    system: TransportSystem,
    total_displacement_squared,
    squared_displacement_sum,
    squared_hop_sum,
    time,
    estimator: str,
) -> TransportEstimate:
    """Ratio-of-sums values and jackknife errors from per-piece sums (blocks or runs).

    Every argument after ``system`` has one entry per independent piece:
    its |dR|^2, sum_i |dr_i|^2, sum of squared hop lengths, and duration.
    """
    pieces = [np.asarray(values, dtype=float).ravel() for values in
              (total_displacement_squared, squared_displacement_sum, squared_hop_sum, time)]
    count = len(pieces[0])
    totals = [values.sum() for values in pieces]
    values = system.coefficients(*totals)
    errors = {name: math.nan for name in TRANSPORT_QUANTITIES}
    if count >= 2:
        # Leave one piece out at a time.
        jackknife = system.coefficients(*[total - values_ for total, values_ in zip(totals, pieces)])
        for name in TRANSPORT_QUANTITIES:
            replicas = np.asarray(jackknife[name], dtype=float)
            errors[name] = float(np.sqrt((count - 1) / count * np.sum((replicas - replicas.mean()) ** 2)))
    fields = {}
    for name in TRANSPORT_QUANTITIES:
        fields[name] = float(values[name])
        fields[f"{name}_error"] = errors[name]
    return TransportEstimate(estimator=estimator, samples=count, **fields)


def block_estimate(results: "Results") -> TransportEstimate:
    """The ``"blocks"`` estimator (see the module docstring)."""
    blocks = results.blocks
    system = results.transport_system
    if system is None or len(blocks) == 0:
        return _empty("blocks")
    total = blocks[["total_displacement_x", "total_displacement_y", "total_displacement_z"]].to_numpy()
    return estimate_from_sums(
        system,
        np.sum(total**2, axis=1),
        blocks["squared_displacement_sum"].to_numpy(),
        blocks["squared_hop_sum"].to_numpy(),
        (blocks["end_time"] - blocks["start_time"]).to_numpy(),
        "blocks",
    )


def start_estimate(results: "Results") -> TransportEstimate:
    """The ``"start"`` estimator: the last sample of ``series``, without errors."""
    series = results.series
    fields = {}
    for name in TRANSPORT_QUANTITIES:
        values = series[name].to_numpy() if name in series else np.zeros(0)
        fields[name] = float(values[-1]) if len(values) else math.nan
        fields[f"{name}_error"] = math.nan
    return TransportEstimate(estimator="start", samples=1 if len(series) else 0, **fields)


def _empty(estimator: str) -> TransportEstimate:
    fields = {name: math.nan for name in TRANSPORT_QUANTITIES}
    fields.update({f"{name}_error": math.nan for name in TRANSPORT_QUANTITIES})
    return TransportEstimate(estimator=estimator, samples=0, **fields)


TRANSPORT_ESTIMATORS: dict[str, Callable[["Results"], TransportEstimate]] = {
    "blocks": block_estimate,
    "start": start_estimate,
}


def register_transport_estimator(name: str, *, replace: bool = False):
    """Decorator registering ``function(results) -> TransportEstimate`` as estimator ``name``."""

    def decorator(function):
        existing = TRANSPORT_ESTIMATORS.get(name)
        if existing is not None and existing is not function and not replace:
            raise ValueError(f"Transport estimator {name!r} is already registered; pass replace=True to override it")
        TRANSPORT_ESTIMATORS[name] = function
        return function

    return decorator
