# Use Energy Changes (ΔE) From External Codes

This guide shows how to give a kMCpy simulation the energy change ΔE of each
hop from a Python function or an external code such as smol, CLEASE, ASE, or a
project-specific cluster expansion.

The main rule is simple:

```text
delta_e = E_after_hop - E_before_hop
```

The ΔE model must return that signed energy difference for the proposed event.
kMCpy combines it with the KRA barrier as:

```text
effective_barrier = e_kra + delta_e / 2
```

In kMCpy, barriers and energy changes are in `meV`. If a
callable or external code returns `eV`, set `units="eV"` and kMCpy will convert
it.

## Choose The Interface

Use one of these options:

| Use case | Interface |
| --- | --- |
| No ΔE term | `delta_e_model=None` |
| A kMCpy cluster expansion supplies ΔE | `LocalClusterExpansion(..., target="delta_e")` as `delta_e_model` |
| A function or external runtime computes ΔE of the changed sites (fast) | `ExternalDeltaEModel(delta_fn=...)` |
| An external code only gives total energies (simple, slower) | `ExternalDeltaEModel(energy_fn=...)` |

`ExternalDeltaEModel` handles both simple kMCpy-native callables and mapped external
codes. If no mapping is supplied, it uses kMCpy's active-site order and
occupation labels directly. If an external code has its own site order or state
labels, provide `external_sites` and `state_mapping`; kMCpy builds the mapping once
before the KMC loop and then updates only event endpoints.

Both parts of a `LCEBarrierModel` are `PropertyModel` objects, evaluated
with `predict(events=..., event_indices=..., state=...)`. A
`LocalClusterExpansion` with `target="delta_e"` and `ExternalDeltaEModel` both
return `E_after_hop - E_before_hop` for the direction the event would happen
from the current occupation.

## What kMCpy Stores

kMCpy stores the simulation occupation as a compact active-site list:

```python
state.occupations
```

For a binary mobile-ion/vacancy model this often looks like:

```text
0 = mobile ion
1 = vacancy
```

For multicomponent models, states may be `0`, `1`, `2`, etc. These integers are
kMCpy state labels. External codes often use a different site order and
different occupation labels, so you must provide mappings.

## Optional Mappings

Mappings are only needed when an external code uses a different site order or
different occupation labels.

`external_sites` maps from kMCpy active-site index to the external code's site
index:

```python
external_sites = {
    0: 12,  # kMCpy active site 0 is external site 12
    1: 18,
    2: 19,
}
```

`state_mapping` maps from kMCpy state index to the external occupation value:

```python
state_mapping = {
    0: 0,  # kMCpy mobile-ion state -> smol occupation code
    1: 1,  # kMCpy vacancy state -> smol occupation code
    2: 2,  # another species
}
```

For CLEASE or ASE, the external value may be a symbol:

```python
state_mapping = {
    0: "Li",
    1: "X",
}
```

If the same kMCpy state number means different external values on different
sublattices, use `state_mapping_by_site`:

```python
state_mapping_by_site = {
    0: {0: 0, 1: 1},
    1: {0: 3, 1: 4},
}
```

kMCpy validates the site mapping during initialization. If an `event_lib` is
available, it also checks that the endpoint state mappings needed by the events
are present before the KMC loop starts.

During initialization, readable dictionaries/lists are converted to runtime
lookup arrays:

```text
site_lookup[kmcpy_active_site] -> external_site
state_lookup[kmcpy_state] -> external_occupation_value
state_lookup_by_site[kmcpy_site][kmcpy_state] -> external_occupation_value
```

The KMC loop then uses array indexing for event endpoints. It does not walk the
mapping dictionaries for every proposed hop.

## Build The External Site Mapping

Build `external_sites` after the external code has finalized its site order.
kMCpy's side is the simulated lattice's active-site order,
`active_site_order = lattice.active_site_order` (after `make_supercell`). The
dictionary direction is always:

```python
external_sites[kmcpy_active_site_index] = external_site_index
```

If the external object is built directly from kMCpy's active-site structure and
keeps the same order, no site mapping is needed:

```python
active_structure = active_site_order.active_structure()
external_runtime = build_external_runtime(active_structure)

delta_e_model = ExternalDeltaEModel(
    runtime=external_runtime,
    delta_fn=external_delta,
    state_mapping=kmcpy_state_to_external_value,
    units="eV",
)
```

If the external structure preserves site properties, use the
`_kmcpy_active_site_index` property. This works for either active-only
structures or full structures with fixed sites:

```python
from kmcpy.structure.active_site_order import ACTIVE_SITE_PROPERTY


def external_sites_from_property(external_structure, active_site_order):
    external_sites = {}

    for external_index, site in enumerate(external_structure):
        active_index = site.properties.get(ACTIVE_SITE_PROPERTY)
        if active_index is None or int(active_index) < 0:
            continue
        external_sites[int(active_index)] = int(external_index)

    if len(external_sites) != active_site_order.active_site_count:
        raise ValueError("External structure does not contain every active site.")

    return external_sites
```

If the external code drops site properties, match coordinates once before the
KMC run:

```python
import numpy as np


def external_sites_from_coordinates(
    external_structure,
    active_site_order,
    tol=1e-3,
):
    active_structure = active_site_order.active_structure()
    external_sites = {}
    used_external_sites = set()

    for active_index, active_site in enumerate(active_structure):
        distances = external_structure.lattice.get_all_distances(
            [active_site.frac_coords],
            external_structure.frac_coords,
        )[0]
        external_index = int(np.argmin(distances))

        if float(distances[external_index]) > tol:
            raise ValueError(f"No external site matches active site {active_index}.")
        if external_index in used_external_sites:
            raise ValueError("Two active sites map to the same external site.")

        external_sites[active_index] = external_index
        used_external_sites.add(external_index)

    return external_sites
```

Coordinate matching is a setup step, not a per-event operation. Store the
resulting dictionary in the `ExternalDeltaEModel`; kMCpy converts it to an array in
`initialize_state(...)`.

## Site-Order Traceability

kMCpy's own compact active-site order is `lattice.active_site_order`, the
same order used when structures, events, and occupations are loaded. When a
`ExternalDeltaEModel` is initialized during a normal KMC run, kMCpy passes
that map to the model. The model records:

- `active_site_order_hash`: the fingerprint of the kMCpy active-site order
  (`lattice.active_site_order.fingerprint`).
- `external_site_order_hash`: a hash of the active-site to external-site
  mapping and external occupation size.

These hashes are serialized with the model so model files can be traced
back to the exact active-site order and external mapping they were built
against. If you construct the model manually, pass the index map explicitly:

```python
delta_e_model = ExternalDeltaEModel(
    runtime=external_evaluator,
    delta_fn=external_delta,
    external_sites=kmcpy_to_external_site,
    state_mapping=kmcpy_state_to_external_value,
    active_site_order=active_site_order,
    units="eV",
)
```

## Runtime Lifecycle

When mappings or an external runtime are used, `ExternalDeltaEModel` does three
things:

1. At setup, it builds site/state lookup arrays and one external occupation
   array from the initial kMCpy occupation.
2. For a proposed event, it maps only the two endpoint changes and calls your
   `delta_fn`.
3. After an accepted event, it optionally calls your `apply_fn`, then updates
   only the two changed external occupation entries.

So the full occupation conversion happens once, not every event.

## Interaction Range

After a hop, kMCpy updates only the rates of events that read one of the two
changed sites. For an LCE barrier, an event reads its own sites and its local
environment. An external energy change `E_after_hop - E_before_hop` reads every
site that shares a cluster with one of the event's end sites, which can reach
past the event cutoff. Tell kMCpy that range with `interaction_cutoff`
(Angstrom), set to the largest cluster diameter of the external model:

```python
delta_e_model = ExternalDeltaEModel(
    runtime=smol_processor,
    delta_fn=smol_delta,
    interaction_cutoff=7.0,  # largest cluster diameter of the smol expansion
    units="eV",
)
```

An event's rate is then updated whenever a site within 7 Angstrom of either end
site changes. Without `interaction_cutoff`, kMCpy updates an event only when its
own sites or local environment change, and warns at the start of a run: if the
external model reaches further, those rates go stale.

## Smol-Style Example

For smol, keep the smol processor as the runtime object. The delta function
turns kMCpy's mapped endpoint changes into smol-style flips:

```python
import numpy as np

from kmcpy.models import LCEBarrierModel, ExternalDeltaEModel


def smol_delta(runtime, external_occupation, changes, coefficients):
    flips = [change.as_flip() for change in changes]
    delta_features = runtime.compute_feature_vector_change(
        external_occupation,
        flips,
    )
    return float(np.dot(delta_features, coefficients))  # eV


delta_e_model = ExternalDeltaEModel(
    runtime=smol_processor,
    delta_fn=smol_delta,
    delta_kwargs={"coefficients": smol_coefficients},
    external_sites=kmcpy_to_smol_site,
    state_mapping=kmcpy_state_to_smol_code,
    external_dtype="int32",
    units="eV",
)

model = LCEBarrierModel(
    kra_model=kra_lce_model,
    delta_e_model=delta_e_model,
)
```

`predict(...)` does not mutate `external_occupation`. kMCpy updates the
cached external occupation only after the event is accepted.

## CLEASE-Style Example

For CLEASE or ASE, keep the evaluator as the runtime object. The delta function
evaluates the proposed local changes; the apply function commits accepted
changes to the external evaluator.

```python
from kmcpy.models import LCEBarrierModel, ExternalDeltaEModel


def clease_delta(runtime, external_occupation, changes):
    system_changes = [
        make_system_change(
            change.external_site,
            change.old_value,
            change.new_value,
        )
        for change in changes
    ]
    return runtime.get_energy_given_change(system_changes) - runtime.get_energy()


def clease_apply(runtime, external_occupation, changes):
    system_changes = [
        make_system_change(
            change.external_site,
            change.old_value,
            change.new_value,
        )
        for change in changes
    ]
    runtime.apply_system_changes(system_changes, keep=True)


delta_e_model = ExternalDeltaEModel(
    runtime=clease_evaluator,
    delta_fn=clease_delta,
    apply_fn=clease_apply,
    external_sites=kmcpy_to_clease_site,
    state_mapping={0: "Li", 1: "X"},
    units="eV",
)

model = LCEBarrierModel(
    kra_model=kra_lce_model,
    delta_e_model=delta_e_model,
)
```

The `external_occupation` argument is still updated by kMCpy after accepted
events. Use `apply_fn` only for external runtime state that kMCpy cannot update
itself, such as a live evaluator or calculator.

## Model Files

Live Python objects cannot be serialized into model files. For file-based
workflows, provide factory references instead:

```python
delta_e_model = ExternalDeltaEModel(
    runtime_ref="my_project.smol_site_energy:build_processor",
    runtime_kwargs={"model_file": "smol_ce.json"},
    delta_ref="my_project.smol_site_energy:smol_delta",
    delta_kwargs={"coefficients_file": "eci.npy"},
    external_sites=kmcpy_to_smol_site,
    state_mapping=kmcpy_state_to_smol_code,
    external_dtype="int32",
    units="eV",
)

delta_e_model.to("delta_e.json")
```

At runtime, kMCpy resolves `runtime_ref`, `delta_ref` (or `energy_ref`), and
`apply_ref` from their import paths. Model files from before 0.5
(`SiteEnergyModel`, `compute_ref`, `site_mapping`) still load.

## Total Energies Only

If the external code can only compute the total energy of a configuration
(for example an ASE calculator), give `energy_fn` instead of `delta_fn`. It is
called with the external occupation (and `runtime` if it asks for it):

```python
def total_energy(runtime, external_occupation):
    return runtime.energy_of(external_occupation)  # eV


delta_e_model = ExternalDeltaEModel(
    runtime=calculator,
    energy_fn=total_energy,
    external_sites=kmcpy_to_external_site,
    state_mapping=kmcpy_state_to_external_value,
    units="eV",
)
```

kMCpy computes the energy after the hop and subtracts the energy before it
(cached until the next accepted event): one total-energy evaluation for every
rate update, which is much slower than `delta_fn`. Use `delta_fn` when the
code can compute energy changes.

## Direct Callable Example

For a kMCpy-native callable, omit `external_sites` and `state_mapping`. The
callable can accept only the arguments it needs.

```python
from kmcpy.models import ExternalDeltaEModel

delta_e_model = ExternalDeltaEModel(
    delta_ref="my_project.energy:delta_e",
    units="eV",
    delta_kwargs={"model_file": "site_ce.json"},
)
```

The callable receives:

```python
def delta_e(event, state, model_file):
    return 0.04  # E_after - E_before, in eV
```

Do not use this pattern if the callable rebuilds a full smol or CLEASE
occupation object every time it is called. Keep the external runtime in
`ExternalDeltaEModel` and provide mappings instead.

## No ΔE Term

If the KRA model already contains everything you need, omit the ΔE model:

```python
model = LCEBarrierModel(
    kra_model=kra_lce_model,
    delta_e_model=None,
)
```

## Checklist

Before running a simulation, check:

- `delta_fn` returns `E_after_hop - E_before_hop`, not an absolute energy.
- `units` matches the model output.
- `interaction_cutoff` is at least the largest cluster diameter of the
  external model.
- `external_sites` covers every kMCpy active site.
- `state_mapping` or `state_mapping_by_site` covers every state needed by the
  events.
- `delta_fn` does not mutate the external occupation for proposed events.
- `apply_fn` mutates only accepted events.
- Full occupation and mapping conversion happens in `initialize_state(...)`,
  not in `predict(...)`.
