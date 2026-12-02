# Local Environments And NEB Data

This page is for the LCE branch of the workflow. If you use a
[`LocalBarrierModel`][kmcpy.models.local_barrier_model.LocalBarrierModel] with hand-written
rules, you can skip this page and continue to [Prepare Input And Run kMC](run_kmc.md).

You need the unfitted `model` from [Choose And Build A Model](models.md). This
page chooses which NEB calculations to run and reads their results as
`NEBEntry` objects.

## Choose Configurations

The model knows its hop (`Na1 -> Na2`) and local environment, so it can list
configurations of that environment as initial/final structures for NEB
calculations:

```python
supercell = lattice.make_supercell((2, 2, 1), in_place=False)   # or the unit cell `lattice`
pairs = model.endpoint_pairs(supercell, variable_species=["Si", "P"], max_results=20)
for index, pair in enumerate(pairs):
    pair.initial.to(f"neb/{index:03d}/initial.vasp")
    pair.final.to(f"neb/{index:03d}/final.vasp")
```

- The first argument is the cell of the NEB calculations: the unit cell or a
  supercell. Both endpoints have the same atom order.
- `variable_species`: species to vary on the local sites; `species_counts`
  (e.g. `{"Si": 2, "P": 1}`) fixes the composition. The two hop sites are set
  by each pair (ion at the start, vacancy at the end), so they are neither
  varied nor counted.
- `max_results`: safety limit on the number of configurations.
- `unique=True`: keep one pair of each set that is the same NEB calculation
  by symmetry, with `pair.metadata["equivalent_pairs"]` counting the set.
  High-symmetry hops repeat a lot: for Li hops in a 4x4x1 LiCoO2 cell, 256
  configurations are 84 distinct calculations. `max_results` applies
  before pairs are merged.

kMCpy prepares the ordered endpoints; it does not write VASP inputs or
interpolate images. You can also build NEB cells yourself: only the local
environment around the hop is used. For full control over the enumeration,
use [`LocalEnvironmentEnumerator`][kmcpy.structure.local_environment_enumerator.LocalEnvironmentEnumerator]
directly.

For more options, see [Enumerate Local Environments](../howto/local_environment_enumeration.md).

## Read NEB Results

An [`NEBEntry`][kmcpy.io.neb.entry.NEBEntry] is one NEB calculation: the two endpoint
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

An entry is one hop between neighboring sites. For an NEB through an
intermediate site (e.g. Na2 -> Na1 -> Na2'), read each hop separately:

```python
entries += [
    NEBEntry.from_vasp_dir(path, images=(0, 5)),    # Na2 -> Na1
    NEBEntry.from_vasp_dir(path, images=(5, 10)),   # Na1 -> Na2'
]
```

Image 5 (the intermediate site) is then the final structure of the first hop
and the initial structure of the second. An entry whose energies have a
minimum part-way along warns and names the image, so a whole path is not
fitted as one hop by mistake (`entry.intermediate_minima()` lists them).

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

1. Both endpoints are placed on the lattice. The fixed atoms (the framework,
   e.g. Zr and O) are matched to the lattice's unit cell, which the model
   stores, and every atom is moved to its lattice site. So the NEB cell can
   be any supercell of the lattice, also a non-diagonal one, with DFT lattice
   parameters a few percent off the CIF, turned or with another origin, and
   relaxation does not change what is read. An atom more than 1 angstrom
   from every site that allows it, or between two sites, is an error.
2. The hopping atom is the atom that moves most between `initial` and
   `final`.
3. The local environment is placed at the end of the hop that fits it (the
   `Na1` end for a `site="Na1"` model). An NEB run in the other direction is
   recognized; its `delta_e` is used with the opposite sign.
4. Each local site takes the species of the atom on it, or is vacant if
   there is none.

An entry that does not fit (another kind of hop, or another structure) is
reported by name. Hops around symmetry-equivalent sites are read through the
crystal's symmetry.

Next: [Fit A Local Cluster Expansion](lce_fitting.md).
