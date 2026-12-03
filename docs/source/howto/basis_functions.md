# Basis Functions

Basis functions convert occupation states into numerical features for local
cluster expansion. kMCpy uses one basis, the discrete Chebyshev basis
([`ChebyshevBasis`][kmcpy.models.basis.ChebyshevBasis]); there is nothing to
choose, but the species order and the number of species per site decide the
features.

## Occupation State Indices

kMCpy stores active-site occupations as state indices. For a site with allowed
species:

```python
["Na", "X"]
```

state `0` means `Na` and state `1` means vacancy `X`.

For:

```python
["Si", "P", "Al"]
```

state `0` means `Si`, state `1` means `P`, and state `2` means `Al`.

The allowed species order in `site_mapping` therefore matters.

## Chebyshev Basis

For a site with `q` allowed species, kMCpy uses `q - 1` non-constant site
functions: the states are equally spaced points `x` in `[-1, 1]`, and the
functions are the polynomials of degree `1 .. q - 1` that are orthonormal on
those points (discrete Chebyshev polynomials). Together with the constant they
satisfy `mean over states of f * g = 1 if f is g, else 0`, so each cluster
feature carries only what lower clusters do not already describe. For two
species this is the spin variable `x = -1, +1`.

| State | `q = 3` (`["Na", "K", "X"]`) | `phi_1` | `phi_2` |
|---|---|---|---|
| 0 | Na | -1.2247 | 0.7071 |
| 1 | K | 0 | -1.4142 |
| 2 | X | 1.2247 | 0.7071 |

A cluster feature is a product of site functions over the sites of the
cluster, summed over the clusters of an orbit. With more than two species,
each site of a cluster can take a different function (a *decoration*), so
multicomponent sites create more features:

| Site States | Non-Constant Site Functions |
|---|---|
| 2 | 1 |
| 3 | 2 |
| 4 | 3 |

A decoration that puts different functions on symmetry-equivalent sites, such
as `phi_1 phi_2` and `phi_2 phi_1` on a pair of equivalent sites, is one
feature: it is summed over every ordering of each cluster that a symmetry of
the environment allows, so features do not change when the environment is
turned. A pair of two equivalent four-state sites therefore gives 6 decorated
pair features, not `3 x 3`.

!!! note
    Models with three or more species per site built before kMCpy 0.5 used
    neither orthonormal functions nor symmetric decorations; kMCpy warns when it
    loads one. Rebuild and refit them. Binary models are unchanged.

!!! note
    The occupation (0/1) basis is removed in 0.5. Its kMC rates were wrong
    before (the simulation passed species-state indices where the fit used
    occupation values), so model files that use it raise an error when
    loaded: rebuild them with `LCEBarrierModel.build` and fit again. For
    binary sites both bases describe the same models; only the coefficients
    differ.

## Cost

More species per site increases the number of decorated cluster features. The
largest cost usually appears during correlation-matrix construction and fitting,
not during the accepted-hop update itself.

Keep the local cutoff and cluster cutoffs physically motivated. A larger basis
is useful only if the training data can constrain it.

## Practical Rules

- Keep the same `site_mapping` species order throughout fitting and kMC.
- Refit if you change the local site order, cutoff, or allowed species.
- Check the correlation matrix shape before fitting.
