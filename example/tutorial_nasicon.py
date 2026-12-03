#!/usr/bin/env python3
"""NASICON tutorial: plug different rate models and initial states into one setup.

Uses the bundled data in ``tests/files``; run from a source checkout::

    uv run python example/tutorial_nasicon.py                    # fitted LCE model
    uv run python example/tutorial_nasicon.py --model constant   # constant barrier
    uv run python example/tutorial_nasicon.py --na-fraction 0.5  # random start
"""

from __future__ import annotations

import argparse
from pathlib import Path

import kmcpy
from kmcpy.structure import Occupation

DATA = Path(__file__).resolve().parent.parent / "tests" / "files"
SITE_MAPPING = {"Na": ["Na", "X"], "Si": ["Si", "P"]}


def build_model(name: str):
    """The model slot: any rate model fits; only this function changes."""
    if name == "lce":
        # Fitted KRA + site-energy local cluster expansions.
        return DATA / "input" / "model.json"
    if name == "constant":
        # Every Na hop has the same 300 meV barrier.
        return kmcpy.RuleBarrierModel.constant_barrier(300.0)
    raise ValueError(f"Unknown model {name!r}")


def build_occupation(lattice, na_fraction: float | None, seed: int):
    """The occupation slot: a stored initial state or a random occupation."""
    if na_fraction is None:
        return DATA / "input" / "initial_state.json"
    return Occupation.random(lattice, {"Na": na_fraction}, seed=seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["lce", "constant"], default="lce")
    parser.add_argument("--na-fraction", type=float, default=None,
                        help="Start from a random occupation with this Na fraction.")
    parser.add_argument("--temperature", type=float, default=298.0, help="K")
    parser.add_argument("--kmc-passes", type=int, default=100)
    parser.add_argument("--random-seed", type=int, default=12345)
    parser.add_argument("--output", default=None, help="HDF5 result file (default: example/output/<name>.h5)")
    args = parser.parse_args(argv)

    lattice = kmcpy.LatticeStructure.from_cif(
        DATA / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
        site_mapping=SITE_MAPPING,
        primitive=True,
    ).make_supercell((2, 1, 1))
    print(f"{lattice.n_active_sites} active sites, mobile species: {lattice.mobile_species}")

    simulation = kmcpy.Simulation(
        lattice,
        events=kmcpy.HopEvents(
            cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0},
            site="Na1",
        ),
        model=build_model(args.model),
        occupation=build_occupation(lattice, args.na_fraction, args.random_seed),
        temperature=args.temperature,
        attempt_frequency=5e12,
        equilibration_passes=1,
        kmc_passes=args.kmc_passes,
        random_seed=args.random_seed,
        name=f"NASICON_{args.model}",
    )

    # Optional: record an extra property during the run (state.occupation is
    # an Occupation; state.occupations is its list of species indices).
    def na_fraction(state, step, sim_time):
        counts = state.occupation.counts()
        return counts["Na"] / (counts["Na"] + counts["X"])

    simulation.attach(na_fraction, interval=50, name="na_fraction")

    output = Path(args.output or f"example/output/{simulation.settings.name}.h5")
    results = simulation.run(output=output)
    print(f"Model: {args.model}")
    print(f"Tracer diffusivity: {results.tracer_diffusivity:.3e} +/- {results.tracer_diffusivity_error:.1e} cm^2/s")
    print(f"Conductivity:       {results.conductivity:.3f} +/- {results.conductivity_error:.3f} mS/cm")
    print(f"Na fraction:        {results.properties['na_fraction'][-1]['value']:.3f}")
    print(f"Results written to: {output.resolve()}")
    return results


if __name__ == "__main__":
    main()
