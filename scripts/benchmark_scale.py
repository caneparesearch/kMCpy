"""Time and memory per atom of a NASICON simulation setup, for growing supercells.

Not a test: run it by hand (on a machine with enough memory for the largest
size) to see how setup and steps scale::

    python scripts/benchmark_scale.py --shapes 2,2,2 4,4,4 8,8,8

Each shape runs in a fresh process. Columns: atoms in the supercell, events,
then for each stage the wall time in seconds and the peak resident memory
(whole process, MB) after it; the last columns are microseconds per atom of
the whole setup, KB per atom of the peak memory, and microseconds per KMC
step (compiled steps where the model has a kernel; the first call compiles,
so a short warm-up runs first).
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

FILES = Path(__file__).resolve().parents[1] / "tests" / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
# The fitted NASICON LCE of the regression test, with its events.
LCE_MODEL = FILES / "input" / "model.json"
LCE_EVENTS = dict(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1")


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_one(shape: tuple[int, int, int], events_kind: str, steps: int, model_kind: str = "lce") -> dict:
    import numpy as np

    import kmcpy
    from kmcpy.simulator.engine import KMCEngine
    from kmcpy.structure import Occupation

    record: dict = {"shape": list(shape)}
    stages = []

    def stage(name, start):
        stages.append((name, time.perf_counter() - start, _peak_mb()))

    start = time.perf_counter()
    lattice = kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)
    lattice.make_supercell(shape)
    stage("supercell", start)

    start = time.perf_counter()
    if model_kind == "lce":
        generator = kmcpy.HopEvents(**LCE_EVENTS)
    elif events_kind == "hop":
        generator = kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2"))
    else:
        generator = kmcpy.HopEvents(cutoff=4.0, site="Na1")
    events = generator.generate(lattice)
    stage("events", start)

    start = time.perf_counter()
    occupation = Occupation.random(lattice, {"Na": 0.75}, seed=1)
    stage("occupation", start)

    start = time.perf_counter()
    simulation = kmcpy.Simulation(
        lattice,
        events=events,
        model=LCE_MODEL if model_kind == "lce" else kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=occupation,
        temperature=573.0,
        kmc_passes=1,
        random_seed=1,
    )
    engine = KMCEngine(simulation)
    stage("engine", start)

    engine.rng = np.random.default_rng(1)
    compiled = engine._compiled_steps()
    engine._run_steps(min(steps, 1000), compiled)  # warm-up (compilation)
    start = time.perf_counter()
    engine._run_steps(steps, compiled)
    step_us = (time.perf_counter() - start) / steps * 1e6

    atoms = len(lattice.template_structure) * int(np.prod(shape))
    setup = sum(seconds for _, seconds, _ in stages)
    record.update(
        atoms=atoms,
        events=len(events),
        stages=[[name, round(seconds, 3), round(mb, 1)] for name, seconds, mb in stages],
        setup_us_per_atom=round(setup / atoms * 1e6, 2),
        peak_kb_per_atom=round(stages[-1][2] * 1024 / atoms, 3),
        step_us=round(step_us, 3),
        compiled=compiled is not None,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shapes", nargs="+", default=["2,2,2", "4,4,4", "8,8,8"], help="supercell shapes a,b,c")
    parser.add_argument("--model", choices=["lce", "constant"], default="lce",
                        help="lce: the fitted NASICON LCE (compiled steps, site events); constant: a constant barrier")
    parser.add_argument("--events", choices=["hop", "site"], default="hop", help="events of the constant model")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--one", help=argparse.SUPPRESS)  # internal: run one shape in this process
    args = parser.parse_args()

    if args.one:
        shape = tuple(int(value) for value in args.one.split(","))
        print(json.dumps(run_one(shape, args.events, args.steps, args.model)))
        return

    for text in args.shapes:
        result = subprocess.run(
            [sys.executable, __file__, "--one", text, "--events", args.events, "--model", args.model, "--steps", str(args.steps)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"{text}: failed\n{result.stderr[-2000:]}")
            continue
        record = json.loads(result.stdout.strip().splitlines()[-1])
        stages = "  ".join(f"{name} {seconds:.2f}s/{mb:.0f}MB" for name, seconds, mb in record["stages"])
        print(
            f"{text:>10}  atoms {record['atoms']:>10}  events {record['events']:>10}  {stages}  "
            f"setup {record['setup_us_per_atom']:.1f} us/atom  peak {record['peak_kb_per_atom']:.2f} KB/atom  "
            f"step {record['step_us']:.2f} us{'' if record['compiled'] else ' (python)'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
