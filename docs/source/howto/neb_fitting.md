# NEB Fitting Details

The tutorial pages [Local Environments And NEB Data](../tutorial/local_environments_neb.md)
and [Fit A Local Cluster Expansion](../tutorial/lce_fitting.md) cover the
workflow. This page collects details and the migration from `NEBDataLoader`,
which was removed in 0.4.0.

## Matching Rules

`model.fit(entries)` reads each `NEBEntry` without placing its cell in the
lattice; only the local environment around the hop matters.

- **Hop**: the atom that moves most between `initial` and `final`. Both
  endpoints must have the same atom order; their cells may differ by up to
  5% (endpoints relaxed with a free cell). Paths through an intermediate
  site are read one hop at a time with `images=(start, end)`.
- **Center end**: the local environment is tried at the initial position of
  the hopping atom, then at its final position; the first that fits is used.
  If it is the final position, the entry is read as the reverse hop: `e_kra`
  is unchanged and `delta_e` changes sign.
- **Sites**: each local site takes the atom within 1 angstrom of it, or is
  vacant if there is none (only sites that may be vacant can be empty). An
  atom of a species the site does not allow is an error.
- **Cell check**: before anything else, the NEB cell vectors must be
  whole-number combinations of the model's lattice vectors (any supercell,
  including non-diagonal ones), within 5% to allow for DFT lattice
  parameters. A rotated cell gives non-whole numbers and is rejected; the
  origin does not matter. `model.endpoint_pairs(lattice.make_supercell((2, 2, 1),
  in_place=False), ...)` makes NEB endpoints in a larger cell with the right
  orientation and the same atom order in both endpoints.
- **Symmetry**: environments of symmetry-equivalent sites are read through
  the crystal's symmetry rotations. A rotation is used only if the fixed
  atoms near the environment (e.g. the framework O, Zr, Co) are found at
  their rotated positions too, so a wrong orientation or a hop of another
  kind is rejected instead of being read as vacancies. Models saved before
  kMCpy recorded these atoms are read without this check; rebuild them with
  `CompositeLCEModel.build(...)` to get it.

`model.kra_model.match_neb_entry(entry)` returns the local occupation and the
direction for one entry, which helps when an entry is rejected.

## Model File

`model.to("model.json")` stores both fitted parts, the entries of the last
fit, and its report (`alpha`, weights, excluded entries, RMSE, LOOCV, and the
per-entry values). `kmcpy.BaseModel.load("model.json")` restores all of it:

```python
model = kmcpy.BaseModel.load("model.json")
model.fit(model.entries + new_entries)      # add NEB results and refit
```

Models built before this version cannot read NEB entries (they do not store
the allowed species of their local sites); rebuild them with
`CompositeLCEModel.build(...)`.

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
