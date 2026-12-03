"""Several runs of one simulation with different seeds: ``EnsembleResults``.

``Simulation.run_seeds(seeds)`` runs the same simulation once per seed and
returns an ``EnsembleResults``. Its transport values are ratios of sums over
runs (|R|^2 is summed over runs before dividing, never a mean of per-run
ratios), and the errors come from the spread between runs (jackknife over
runs). Runs are independent, so this is the most reliable error estimate;
it needs a few runs (errors are NaN with one).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from kmcpy.simulator.results import Results
from kmcpy.simulator.transport import TransportEstimate, TransportSystem, estimate_from_sums


class EnsembleResults:
    """The ``Results`` of several runs of one simulation, and estimates over all of them.

    ``results`` and ``seeds`` list the runs in order. The transport
    attributes (``jump_diffusivity``, ``tracer_diffusivity``,
    ``conductivity``, ``havens_ratio``, ``correlation_factor``, each with
    ``<name>_error``) use ``transport()``:

    - ``"runs"`` (default): each run is one sample, over its whole
      production run; errors are jackknife errors over runs;
    - ``"blocks"``: the blocks of all runs pooled; errors are jackknife
      errors over blocks.

    ``EnsembleResults.from_files(paths)`` reads the result files of the runs.
    """

    ESTIMATORS = ("runs", "blocks")

    def __init__(self, results: Sequence[Results]) -> None:
        self.results = list(results)
        if not self.results:
            raise ValueError("An ensemble needs at least one run")
        systems = {r.transport_system for r in self.results}
        if None in systems:
            raise ValueError("Every run needs its transport constants (result files from kMCpy 0.5)")
        if len(systems) != 1:
            raise ValueError(
                "The runs simulate different systems (number of mobile ions, volume, charge, "
                f"temperature or dimension differ): {sorted(systems, key=repr)}"
            )
        self.transport_system: TransportSystem = systems.pop()
        self._estimates: dict[str, TransportEstimate] = {}

    @classmethod
    def from_files(cls, paths: Sequence[str | Path]) -> "EnsembleResults":
        return cls([Results.from_file(path) for path in paths])

    @property
    def seeds(self) -> list[int | None]:
        return [r.random_seed for r in self.results]

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[Results]:
        return iter(self.results)

    def __getitem__(self, index: int) -> Results:
        return self.results[index]

    def transport(self, estimator: str = "runs") -> TransportEstimate:
        """Transport coefficients with errors over all runs (``"runs"`` or ``"blocks"``)."""
        if estimator not in self._estimates:
            if estimator == "runs":
                pieces = [_run_sums(r) for r in self.results]
            elif estimator == "blocks":
                pieces = [row for r in self.results for row in _block_sums(r)]
            else:
                raise ValueError(f"Unknown ensemble estimator {estimator!r}; choose from {list(self.ESTIMATORS)}")
            columns = np.array(pieces, dtype=float).reshape(-1, 4).T
            self._estimates[estimator] = estimate_from_sums(self.transport_system, *columns, estimator)
        return self._estimates[estimator]

    @property
    def jump_diffusivity(self) -> float:
        """Jump diffusivity in cm^2/s over all runs (``transport()``)."""
        return self.transport().jump_diffusivity

    @property
    def jump_diffusivity_error(self) -> float:
        return self.transport().jump_diffusivity_error

    @property
    def tracer_diffusivity(self) -> float:
        """Tracer diffusivity in cm^2/s over all runs (``transport()``)."""
        return self.transport().tracer_diffusivity

    @property
    def tracer_diffusivity_error(self) -> float:
        return self.transport().tracer_diffusivity_error

    @property
    def conductivity(self) -> float:
        """Conductivity in mS/cm over all runs (``transport()``)."""
        return self.transport().conductivity

    @property
    def conductivity_error(self) -> float:
        return self.transport().conductivity_error

    @property
    def havens_ratio(self) -> float:
        """Haven ratio D_tracer / D_jump over all runs (``transport()``)."""
        return self.transport().havens_ratio

    @property
    def havens_ratio_error(self) -> float:
        return self.transport().havens_ratio_error

    @property
    def correlation_factor(self) -> float:
        """Correlation factor over all runs (``transport()``)."""
        return self.transport().correlation_factor

    @property
    def correlation_factor_error(self) -> float:
        return self.transport().correlation_factor_error

    def __repr__(self) -> str:
        estimate = self.transport()
        return (
            f"EnsembleResults({len(self)} runs, conductivity={estimate.conductivity:.4g} "
            f"+/- {estimate.conductivity_error:.2g} mS/cm)"
        )


def _run_sums(results: Results) -> tuple[float, float, float, float]:
    """|R|^2, sum_i |r_i|^2, sum of squared hops and duration of a run's production."""
    displacement = results.final_displacement
    total = displacement.sum(axis=0)
    squared_hops = results.final_squared_hop_sum
    if squared_hops is None:  # a file without per-ion sums: from the blocks
        squared_hops = results.blocks["squared_hop_sum"].to_numpy()
    blocks = results.blocks
    start = float(blocks["start_time"].iloc[0]) if len(blocks) else 0.0
    return (
        float(total @ total),
        float(np.einsum("ij,ij->", displacement, displacement)),
        float(np.sum(squared_hops)),
        results.final_time - start,
    )


def _block_sums(results: Results) -> list[tuple[float, float, float, float]]:
    blocks = results.blocks
    total = blocks[["total_displacement_x", "total_displacement_y", "total_displacement_z"]].to_numpy()
    return list(zip(
        np.sum(total**2, axis=1),
        blocks["squared_displacement_sum"],
        blocks["squared_hop_sum"],
        blocks["end_time"] - blocks["start_time"],
    ))
