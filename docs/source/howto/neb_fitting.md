# NEB Fitting Details

The tutorial pages [Local Environments And NEB Data](../tutorial/local_environments_neb.md)
and [Fit A Local Cluster Expansion](../tutorial/lce_fitting.md) cover the
workflow. This page collects details and the migration from `NEBDataLoader`,
which was removed in 0.4.0.

## Matching Rules

`model.fit(entries)` places each `NEBEntry` on the lattice, then reads the
local environment around the hop.

- **Placing on the lattice**: a cell made from the lattice (e.g. with
  `make_supercell`, then relaxed) is used as it is. Any other cell is
  matched to the model's unit cell (`unit_cell` in the model file), with
  each site's allowed species and vacancies, by `atommatch`. This gives
  the supercell of the NEB cell (any, including non-diagonal ones), its
  turn and its origin shift. The cell may be strained by up to 5%. Every atom of both endpoints is then moved to its
  lattice site (`kmcpy.structure.alignment.CellAlignment`), so relaxation
  does not change what is read. An atom more than 1 angstrom from every
  site that allows it, between two sites, or of a species the lattice does
  not have is an error, as is a structure that matches no supercell of the
  lattice. When the lattice is symmetric, a turned cell is read as one of
  its symmetry-equivalent configurations, which have the same features.
  Models built
  before kMCpy 0.5 do not store their unit cell; rebuild them with
  `LCEBarrierModel.build(...)`.
- **Hop**: the atom that moves most between `initial` and `final`. Both
  endpoints must have the same atom order; their cells may differ by up to
  5% (endpoints relaxed with a free cell). Paths through an intermediate
  site are read one hop at a time with `images=(start, end)`.
- **Center end**: the local environment is tried at the initial position of
  the hopping atom, then at its final position; the first that fits is used.
  If it is the final position, the entry is read as the reverse hop: `e_kra`
  is unchanged and `delta_e` changes sign.
- **Sites**: each local site takes the atom on it, or is vacant if there is
  none (only sites that may be vacant can be empty). An atom of a species the
  site does not allow is an error.
- **Symmetry**: environments of symmetry-equivalent sites are read through
  the crystal's symmetry rotations. A rotation is used only if the fixed
  atoms near the environment (e.g. the framework O, Zr, Co) are found at
  their rotated positions too, so a wrong orientation or a hop of another
  kind is rejected instead of being read as vacancies. Models saved before
  kMCpy recorded these atoms are read without this check; rebuild them with
  `LCEBarrierModel.build(...)` to get it.

`kmcpy.io.neb.match_neb_entry(model.kra_model.cluster_space, entry)` returns the local occupation and the
direction for one entry, which helps when an entry is rejected.

## Model File

`model.to("model.json")` stores both fitted parts, the entries of the last
fit, and its report (`alpha`, weights, excluded entries, RMSE, LOOCV, and the
per-entry values). `kmcpy.RateModel.load("model.json")` restores all of it:

```python
model = kmcpy.RateModel.load("model.json")
model.fit(model.entries + new_entries)      # add NEB results and refit
```

Models built before this version cannot read NEB entries (they do not store
the allowed species of their local sites); rebuild them with
`LCEBarrierModel.build(...)`.

## Migrating From NEBDataLoader

`NEBDataLoader` held one target value per structure and needed a separate
loader and fit for the KRA and site parts. It was removed in 0.4.0.

| Before | Now |
|---|---|
| compute `E_KRA` and `dE` by hand | `NEBEntry` from the NEB energies |
| `NEBDataLoader(model=kra).add_structure(structure, e_kra)` | a list of `NEBEntry` |
| `loader.write_fitting_inputs(...)` + `kra.fit(**files, alpha=...)` | `model.fit(entries, alpha=...)` |
| separate loader and fit for the site LCE | the same `model.fit` call |
| `tol=` for relaxed structures | not needed |

## Occupation And Basis Convention

With `basis_type="chebyshev"`, kMCpy stores occupations as discrete state
indices in the order of `site_mapping`. For example,
`site_mapping = {"Na": ["Na", "X"]}` uses `Na = 0` and `X = 1`, and
`{"Al": ["Al", "X", "Mg", "Si"]}` uses `Al = 0`, `X = 1`, `Mg = 2`, `Si = 3`.

A site with `q` allowed states contributes `q - 1` non-constant Chebyshev basis
functions to decorated LCE cluster features.
