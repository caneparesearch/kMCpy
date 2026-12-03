#!/usr/bin/env python3
"""Minimal kMCpy run: Na diffusion in NASICON with a fitted LCE model.

Uses the bundled data in ``tests/files``; run from a source checkout::

    uv run python example/minimal_example.py
"""

from __future__ import annotations

from pathlib import Path

import kmcpy

DATA = Path(__file__).resolve().parent.parent / "tests" / "files"


def main(output: str | Path = "example/output/minimal.h5", kmc_passes: int = 100):
    # 1. The lattice: every site and what it may hold (Na or vacancy, Si or
    #    P; the rest is fixed), made into the simulated supercell.
    lattice = kmcpy.LatticeStructure.from_cif(
        DATA / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
        site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
        primitive=True,
    ).make_supercell((2, 1, 1))

    # 2. Plug in events, a rate model, and an initial occupation.
    simulation = kmcpy.Simulation(
        lattice,
        # Na1 <-> Na2 hops; the local environment (Na and Si neighbors within
        # 4 Angstrom) must match the one the LCE model was fitted on.
        events=kmcpy.HopEvents(
            cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0},
            site="Na1",
        ),
        model=DATA / "input" / "model.json",
        occupation=DATA / "input" / "initial_state.json",
        # 3. Run settings. The mobile ion and its charge are taken from the
        #    site mapping and the structure.
        temperature=298.0,
        attempt_frequency=5e12,
        equilibration_passes=1,
        kmc_passes=kmc_passes,
        random_seed=12345,
        name="MinimalExample",
    )

    # 4. Run; the results are also written to an HDF5 file
    #    (kmcpy.Results.from_file reads it back).
    results = simulation.run(output=output)
    # Values and errors come from blocks of the run (n_blocks, default 10).
    print(f"Tracer diffusivity: {results.tracer_diffusivity:.3e} +/- {results.tracer_diffusivity_error:.1e} cm^2/s")
    print(f"Conductivity:       {results.conductivity:.3f} +/- {results.conductivity_error:.3f} mS/cm")
    print(f"Results written to: {Path(output).resolve()}")
    return results


if __name__ == "__main__":
    main()
