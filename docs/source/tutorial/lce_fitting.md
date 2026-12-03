# Fit A Local Cluster Expansion

This page starts with the unfitted `model` from
[Choose And Build A Model](models.md) and the NEB `entries` from
[Local Environments And NEB Data](local_environments_neb.md). Fitting finds the
coefficients (ECIs) of the cluster space the model already defines; it does
not change the local environment or the clusters.

## Auto Mode

```python
report = model.fit(entries)
print(report)
model.to("model.json")
```

```text
kra (e_kra): 40 entries, 7/19 non-zero ECIs, alpha = 0.398 (cross-validation)
  RMSE = 6.1 meV, LOOCV = 9.4 meV
  largest errors: neb/017 +21.0, neb/004 -14.2, ...
site (delta_e): 40 entries, 9/19 non-zero ECIs, alpha = 0.0398 (cross-validation)
  RMSE = 8.3 meV, LOOCV = 12.0 meV
  largest errors: ...
```

The KRA part is fitted to `entry.e_kra` and the site part to `entry.delta_e`,
all entries with weight 1, and the Lasso `alpha` of each part is chosen by
leave-one-out cross-validation. `model.json` is the only file to keep: it
holds the fitted model, the entries, and the report, so it can be refitted
later.

## Manual Mode

Every fitting choice is an argument of the same `fit` call. Fitting is
usually iterative: look at the report, change something, and call `fit`
again.

```python
report = model.fit(
    entries,
    alpha={"kra": 1e-2, "site": 1e-1},                  # or one number for both parts
    weights={"kra": {"neb/012": 0.2}, "site": None},    # entries not listed keep weight 1
    exclude=["neb/007"],                                # leave entries out of this fit
)
report.table()      # per entry: NEB value, fitted value, error, weight (pandas DataFrame)
report.plot()       # parity plots of fitted vs NEB values
```

- `alpha`: `None` (cross-validation), a number for both parts, or
  `{"kra": ..., "site": ...}`. Larger values give fewer non-zero ECIs.
- `weights`: `{entry name: weight}`, a function `entry -> weight`, or
  `{"kra": ..., "site": ...}` with one of those per part. Use them to trust
  some calculations less or to emphasize low barriers, which dominate
  diffusion.
- `exclude`: entry names to leave out, e.g. a poorly converged NEB.

Refitting is fast; the local environment of each entry is read again on every
call, the cluster space stays the same.

## Use The Model

```python
from kmcpy.structure import Occupation

supercell = lattice.make_supercell((2, 1, 1), in_place=False)
simulation = kmcpy.Simulation(
    supercell,
    model="model.json",
    occupation=Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=1),
    temperature=600.0,
    kmc_passes=1000,
)
```

No `events=` is needed: the model records its hop (`Na1 -> Na2`) and local
environment, and the simulation generates the matching events
(`model.hop_events()`). If you pass events yourself, they must use the same
environment; the simulation checks this when it starts. In an input file,
leave out the `events:` section the same way.

## Cluster, Orbit, Correlation

A cluster is a set of local sites: point, pair, triplet, or quadruplet. An orbit
is a group of symmetry-equivalent clusters. The cluster space
(`model.kra_model.cluster_space`, a `LocalClusterSpace`) holds them; its
correlation vector evaluates the basis-decorated orbit functions for one local
occupation. `kmcpy.io.neb.neb_correlations(space, entries)` returns it for every entry, if you want
to fit with your own tools (attach the result with `set_parameters`).

For a multicomponent site with `q` allowed states, the Chebyshev basis uses
`q - 1` non-constant site functions. Cluster features are products of these site
functions, so multicomponent sites add more decorated features.

## Underfit And Overfit

NEB data is usually expensive, so the number of training structures is often
small compared with the number of possible local environments. Do not chase a
perfect training error without checking whether the model is physically useful.

- Underfit: the model has too few active features or too strong regularization;
  both RMSE and LOOCV are large.
- Overfit: RMSE is very small, but LOOCV is large; the model is fitting noise
  or sparse sampling artifacts.

Prefer a stable model with sensible errors and few non-zero ECIs over a model
that only reproduces the training set. If LOOCV stays large, add NEB
calculations for the environments with the largest errors, or use a smaller
cluster space.

## Practical Fitting Checks

Before using an LCE in kMC:

- compare NEB and fitted values with `report.table()` and `report.plot()`,
- check RMSE and LOOCV of both parts,
- look at the entries with the largest errors; a wrong NEB (e.g. a different
  hop) often shows up there,
- keep `model.json`: it records the entries, the choices, and the errors of
  the last fit.

`NEBDataLoader` and the fitting files of kMCpy 0.3 were removed in 0.4.0;
[NEB fitting details](../howto/neb_fitting.md#migrating-from-nebdataloader)
shows how to move to `NEBEntry`.

Next: [Prepare Input And Run kMC](run_kmc.md).
