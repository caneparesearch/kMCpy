# Local Environments And NEB Data

This page is for the LCE branch of the workflow. If you use a
[`LocalBarrierModel`](../modules/local_barrier_model.rst) with hand-written
rules, you can skip this page and continue to [Prepare Input And Run kMC](run_kmc.md).

You need the unfitted `model` from [Choose And Build A Model](models.md). This
page chooses which NEB calculations to run and reads their results as
`NEBEntry` objects.

## Choose Configurations

[`LocalEnvironmentEnumerator`](../modules/local_environment_enumerator.rst)
generates ordered configurations of the local environment around one hop and
turns each into an initial/final pair of structures for an NEB calculation:

```python
from kmcpy.structure import LocalEnvironmentEnumerator

pairs = LocalEnvironmentEnumerator(lattice).endpoint_pairs(
    mobile_ion_indices=(0, 4),   # the hop: active-site indices of its two ends
    center=0,                    # the model's center site
    cutoff=4.0,                  # the model's cutoff
    variable_species=["Si", "P"],
    max_results=20,
)
for index, pair in enumerate(pairs):
    pair.initial.to(f"neb/{index:03d}/initial.vasp")
    pair.final.to(f"neb/{index:03d}/final.vasp")
```

- `mobile_ion_indices`: active-site indices of the two hop ends; the first is
  the center end (the `Na1` site for a `center="Na1"` model).
- `variable_species`: species to vary on the local sites; `species_counts`
  (e.g. `{"Si": 2, "P": 1}`) fixes the composition.
- `max_results`: safety limit on the number of configurations.

kMCpy prepares the ordered endpoints; it does not write VASP inputs or
interpolate images. You can also build NEB cells yourself, for example as a
larger supercell: only the local environment around the hop is used.

For more options, see [Enumerate Local Environments](../howto/local_environment_enumeration.md).

## Read NEB Results

An [`NEBEntry`](../modules/neb.rst) is one NEB calculation: the two endpoint
structures and the energy of every image, in eV. It is plain data, like
pymatgen's `PDEntry`.

From a VASP NEB folder (`00`, `01`, ..., each with an `OUTCAR`), using
pymatgen's `NEBAnalysis`:

```python
from pathlib import Path
from monty.serialization import dumpfn, loadfn
from kmcpy import NEBEntry

entries = [NEBEntry.from_vasp_dir(path) for path in sorted(Path("neb").iterdir())]
dumpfn(entries, "neb_entries.json")          # all NEB data in one file
entries = loadfn("neb_entries.json")
```

If the endpoint `OUTCAR`s are not in the first and last image folders, pass
`relaxation_dirs=("relax/initial", "relax/final")`.

From any other code, give the endpoints and the energies yourself (three values
are enough):

```python
entry = NEBEntry(initial, final, energies=[e_initial, e_ts, e_final], name="neb/000")
```

Each entry provides, in meV:

- `entry.e_kra`: `E_ts - (E_initial + E_final) / 2`, fitted by the KRA part,
- `entry.delta_e`: `E_final - E_initial`, fitted by the site part,
- `entry.barrier`: `E_ts - E_initial`.

The highest image is taken as the transition state.

## What The Model Reads From An Entry

When the model is fitted, it reads each entry locally:

1. The hopping atom is the atom that moves most between `initial` and
   `final`.
2. The local environment is placed at the end of the hop that fits it (the
   `Na1` end for a `center="Na1"` model). An NEB run in the other direction is
   recognized; its `delta_e` is used with the opposite sign.
3. Each local site takes the species of the atom within 1 angstrom of it, or
   is vacant if there is none, so relaxed endpoints work.

NEB cells can be any supercell of the lattice, also non-diagonal ones, with
DFT lattice parameters a few percent off the CIF. They must keep the lattice's
orientation: build them from the lattice (e.g. with `make_supercell`) rather
than re-orienting them in another program. Each cell is checked first, and a
rotated cell, or an entry that does not fit (another kind of hop), is
reported by name. Hops around symmetry-equivalent sites are read through the
crystal's symmetry.

Next: [Fit A Local Cluster Expansion](lce_fitting.md).
