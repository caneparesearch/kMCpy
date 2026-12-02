# Choose And Build A Model

Every kMC event needs a rate. In kMCpy, rates come from a model. Choose the
smallest model that represents the physics you need, then build that model
before preparing the final simulation input.

| Model | Use When | Data Needed |
|---|---|---|
| [`RuleBarrierModel`][kmcpy.models.rule_barrier_model.RuleBarrierModel] | Barriers can be written as explicit local rules. | Constants, count rules, wildcard rules, or exact local environments. |
| [`LocalClusterExpansion`][kmcpy.models.local_cluster_expansion.LocalClusterExpansion] | A local scalar should be fitted from local-environment data. | A reference local lattice, cluster cutoffs, and fitted coefficients from NEB or other target data. |
| [`LCEBarrierModel`][kmcpy.models.lce_barrier_model.LCEBarrierModel] | You have one model for `E_KRA` and optionally another model for site-energy differences. | A fitted KRA model and optional site-energy-difference model. |
| [`SiteEnergyModel`][kmcpy.models.site_energy.SiteEnergyModel] | A callable or external code supplies site-energy differences. | A runtime object or callable plus site/state mappings. |

## Local Barrier Branch

Use `RuleBarrierModel` when the barrier rule is direct and readable. A constant
barrier is the smallest valid model:

```python
from kmcpy.models import RuleBarrierModel

model = RuleBarrierModel.constant_barrier(300.0)  # meV
model.to("rule_barrier_model.json")
```

`constant_barrier(barrier)` takes one required argument:

- `barrier`: activation barrier in meV, used for every valid event.

Rules are evaluated in order. The first matching rule provides the barrier; if
no rule matches, `default_barrier` is used. For species-count rules, provide
`site_species` so kMCpy can translate each active-site occupation state into a
chemical label:

```python
from kmcpy.models import RuleBarrierModel

model = RuleBarrierModel(
    default_barrier=350.0,
    site_species={
        5: {0: "P", 1: "Si"},
        6: {0: "Si", 1: "P"},
        7: {0: "Al", 1: "Si"},
        8: {0: "Si", 1: "P"},
    },
)
model.add_species_count_rule(
    name="si_rich",
    sites="local_env",
    species="Si",
    min_count=3,
    barrier=420.0,
)
model.to("rule_barrier_model.json")
```

The important arguments are:

- `default_barrier`: fallback barrier in meV.
- `site_species`: mapping `{active_site_index: {state_index: species_label}}`
  used by species-count rules.
- `sites`: which sites the rule counts. `"local_env"` counts the event local
  environment. `"canonical"` counts the two mobile-ion endpoints followed by
  the local-environment sites with duplicates removed.
- `min_count`, `max_count`, or `count`: the count condition.
- `barrier`: barrier in meV returned when the rule matches.

For exact-match tables, wildcard patterns, and more rule examples, see
[Use advanced local barrier rules](../howto/rule_barrier_model.md).

## LCE Branch

Use a local cluster expansion (LCE) when barriers should be fitted to NEB
calculations. A `LCEBarrierModel` holds two LCEs on the same local
environment: one for `E_KRA` and one for the site-energy change of a hop. The
effective barrier of a hop is

$$
E_{\mathrm{eff}} = E_{\mathrm{KRA}} + \frac{\Delta E_{\mathrm{site}}}{2}
$$

Building the model is the first of three steps: choose the cluster space
(like choosing a basis set), then [collect NEB entries](local_environments_neb.md),
then [fit](lce_fitting.md). Three objects are involved:

- `LocalLatticeStructure`: the sites around one hop (center, cutoff, order);
- `LocalClusterSpace`: those sites plus the clusters and cluster functions on
  them, i.e. the basis set; it predicts nothing;
- `LocalClusterExpansion`: a cluster space plus fitted coefficients, i.e. a
  barrier model. `LCEBarrierModel` holds two of them (KRA and site energy),
  sharing one cluster space.

```python
import kmcpy

lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif",
    site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
    primitive=True,
)

model = kmcpy.LCEBarrierModel.build(
    lattice,
    site="Na1",                         # hops start from Na1; environment centered on it
    cutoff=4.0,                         # local-environment radius, Angstrom
    cluster_cutoffs={2: 6.0, 3: 6.0},   # pairs and triplets up to 6 Angstrom
)
print(model)
# LCEBarrierModel (0 NEB entries)
#   kra: 12 local sites, 19 cluster functions, not fitted
#   site: 12 local sites, 19 cluster functions, not fitted
```

Check the number of cluster functions before running NEBs: you need clearly
more NEB calculations than cluster functions. Reduce `cluster_cutoffs` (or drop
triplets with `{2: 6.0}`) if there are too many.

The arguments:

- `site`: the site the hops start from (a CIF label, e.g. `"Na1"`); the
  local environment is centered on it, and the hops go to its neighboring
  sites that can hold the mobile ion. The default is the first site that can
  hold a vacancy.
- `hop=("Na1", "Na2")` instead of `site`: an environment centered on each
  Na1-Na2 hop, holding the sites within `cutoff` of either end (see below).
- `cutoff`: radius of the local environment in angstrom. Use the cutoff of
  your events (`kmcpy.HopEvents(cutoff=...)`).
- `cluster_cutoffs`: largest pair (`2`), triplet (`3`), and quadruplet (`4`)
  size in angstrom; sizes not listed are not used. Point clusters are always
  included. `{"kra": {...}, "site": {...}}` gives the two parts different
  clusters.
- `site_energy=False`: build only the KRA part (no site-energy term).

The model records its hop and local environment. It lists NEB configurations
for that hop (`model.endpoint_pairs(...)`) and generates matching events, so
a simulation with this model needs no `events=`.

### Hop-centered environments

With `site=`, the environment is a sphere around the start site, and every
hop from that site shares it. With `hop=`, each hop has its own environment:
the sites within `cutoff` of either end, listed relative to the hop
direction. The site just ahead of the moving ion is the same local site for
every hop, so the model can tell sites in front of the ion from sites behind
it.

```python
model = kmcpy.LCEBarrierModel.build(lattice, hop=("Na1", "Na2"), cutoff=4.0, cluster_cutoffs={2: 4.0})
print(model)
# LCEBarrierModel (0 NEB entries)
#   Na1-Na2 hops, local environment 4.0 Angstrom around either end
#   kra: 14 local sites, 32 cluster functions, not fitted
#   site: 14 local sites, 32 cluster functions, not fitted
```

Clusters share a coefficient only if a symmetry of the crystal that keeps
the hop maps one onto the other. A hop has less symmetry than a site, so a
hop-centered model usually has more cluster functions; keep
`cluster_cutoffs` small. For a hop between two sites of the same kind (for
example Li-Li in LiCoO2), reversing the hop is a symmetry too: the fit keeps
the KRA unchanged and the site-energy change opposite under reversal.

NEB entries are read the same way: kMCpy places the environment on the
midpoint of the moving atom's path, turned to match its direction. The
simulation cell (and the cells passed to `model.endpoint_pairs`) must be
large enough that no site appears twice in a hop's environment.

The model uses the local-site order of the event generator, so it lines up
with events from `kmcpy.HopEvents`; the simulation checks this when it starts.

The fitted scalar of each part is

$$
y(\sigma) = E_0 + \sum_j \alpha_j \Phi_j(\sigma)
$$

where `sigma` is the ordered local occupation vector, `Phi_j` are decorated
cluster-orbit features, and `alpha_j` are fitted coefficients (ECIs).

### Assemble Parts Yourself

`LCEBarrierModel(kra_model=..., delta_e_model=...)` combines separately built
models, for example with your own cluster space or a non-LCE site-energy
model. `delta_e_model` may be omitted.

```python
from kmcpy.models import LocalClusterExpansion, LocalClusterSpace

space = LocalClusterSpace.from_lattice_structure(
    lattice, site="Na1", cutoff=4.0, cluster_cutoffs={2: 6.0, 3: 6.0}
)
print(space)    # LocalClusterSpace: 12 local sites, 19 cluster functions, centered on Na1
kra = LocalClusterExpansion(space)                       # target="kra" (default)
delta_e = LocalClusterExpansion(space, target="delta_e")
model = kmcpy.LCEBarrierModel(kra_model=kra, delta_e_model=delta_e)
```
An LCE with `target="delta_e"` returns the site-energy change for the event's
current direction: its features describe the canonical orientation (from the
first to the second site), and the prediction changes sign when the hop runs
the other way. `LCEBarrierModel` checks that each part has the right target.
A `delta_e` LCE saved before 0.5 loads with `target="kra"`; set
`model.target = "delta_e"` before passing it in.

## External Site-Energy Models

Use `SiteEnergyModel` when an external runtime, such as a cluster-expansion
evaluator, supplies only the site-energy difference. kMCpy initializes the
external occupation once, precomputes array-backed site/state mappings, and then
passes only the changed endpoints to the callable for each proposed event.

See [Use site-energy-difference models](../howto/external_site_energy.md) for
the external-code workflow.
