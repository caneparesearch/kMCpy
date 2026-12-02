# Local Barrier Models

Use `RuleBarrierModel` when the migration barrier can be chosen from explicit
local rules instead of a fitted local cluster expansion.

Good examples are:

- every hop has the same barrier,
- the barrier changes when the local environment is crowded,
- the barrier depends on how many Si/P/Mg sites are nearby,
- a few exact local environments are known from NEB calculations,
- you want a transparent rule-based model before fitting an LCE.

`RuleBarrierModel` is not a fitting tool. It is a direct rule engine: for each
candidate event, it checks the rules in order and uses the first match.

## Choose A Rule Type

| Question | Rule type |
| --- | --- |
| Is every hop the same? | constant barrier (`default_barrier`) |
| Does the barrier depend on how many nearby sites carry a species? | `count` |
| Do you have a table of exact local environments (e.g. from NEB)? | `exact` |

Put specific rules before broad rules. The first matching rule wins.

Rules only use quantities that do not depend on how the local sites are
ordered. A local environment with a rotation axis or a mirror plane has
several equally valid site orders, so a rule like "the third local site is
Na" would give different barriers for equivalent hops. Count rules count
sites; exact rules match an environment in every symmetry-equivalent order.

## Units

All barrier-like numeric values in `RuleBarrierModel` are in meV. This includes
`default_barrier`, rule-level `barrier`, and `properties: {"barrier": ...}`.
`compute_rates(...)` returns event rates in Hz because it multiplies the
Arrhenius factor by `attempt_frequency`, which is also in Hz. Temperature is in
K.

## Basic Setup

1. Build a `RuleBarrierModel` in Python.
2. Add rules from most specific to most general.
3. Add a fallback with `default_barrier` or `default_properties`.
4. Save the model with `model.to("model.json")`.
5. Use the file as the simulation `model` (or `model_file` in a config).

```python
from kmcpy.models import RuleBarrierModel

model = RuleBarrierModel(default_barrier=300.0)
model.add_count_rule(name="crowded", species="Na", min_count=3, barrier=450.0)
model.to("model.json")
```

The file carries Monty metadata, so `Model.load(...)` and the simulation
runner dispatch to `RuleBarrierModel` without a separate `model_type` field:

```json
{
  "@module": "kmcpy.models.rule_barrier_model",
  "@class": "RuleBarrierModel",
  "default_properties": {"barrier": 300.0},
  "rules": [
    {
      "name": "crowded",
      "type": "count",
      "properties": {"barrier": 450.0},
      "species": "Na",
      "sites": "local",
      "min_count": 3
    }
  ]
}
```

## How Rules Are Evaluated

For each candidate event, the model checks rules in list order. The first
matching rule supplies a numeric property dictionary; by default the
`barrier` property (meV) is used.

If no rule matches, `default_properties` are used (`default_barrier=300.0`
means `default_properties={"barrier": 300.0}`); without them the lookup raises
an error with the event sites and current occupations.

`compute_rates(...)` uses the selected barrier in the Arrhenius form:

```text
rate = hop_available * attempt_frequency * exp(-barrier / (kB * temperature))
```

where `hop_available` is 1 only when the current endpoint states match a
mobile-vacancy hop.

## Constant Barrier

```python
model = RuleBarrierModel.constant_barrier(300.0)
```

You can also store other numeric properties (read one with
`rule_value(event=..., state=..., property_name=...)`); `compute_rates(...)`
uses `barrier` unless `probability_property` is changed:

```python
model = RuleBarrierModel(default_properties={"barrier": 300.0, "label_id": 1.0})
```

## Count Rules

A count rule counts the sites carrying one of `species` and compares the count
with `count` (exactly), `min_count` (at least) and/or `max_count` (at most).
Do not combine `count` with `min_count` or `max_count`.

`sites` chooses which sites of the event are counted:

- `"local"` (default): the event's local sites (`event.local_site_indices`),
- `"mobile"`: the two end sites of the hop,
- `"all"`: both.

Species are named as in the lattice structure's allowed species (`"Na"`,
`"Si"`, `"X"` for a vacancy); each site's occupation value is looked up
through that site's allowed species. A list counts any of its species.

```python
model = RuleBarrierModel(default_barrier=300.0)
model.add_count_rule(name="si_rich", species="Si", min_count=4, barrier=420.0)
model.add_count_rule(name="framework_rich", species=["Si", "Al"], min_count=4, barrier=500.0)
model.add_count_rule(name="open_end", species="X", sites="mobile", count=1, barrier=220.0)
```

An integer instead of a name is a species index (the occupation value) and
matches that state on every site. This is for advanced use, e.g. lattices
whose sites list their species in a known order:

```python
model.add_count_rule(name="state_two_rich", species=2, min_count=2, barrier=510.0)
```

Rule dictionaries use the same keys:

```yaml
default_barrier: 300.0
rules:
  - name: si_rich
    type: count
    species: Si
    min_count: 4
    barrier: 420.0
```

## Exact Rules

Use exact rules when you have a table of local environments with known
barriers, e.g. from NEB calculations. An exact rule stores the hop's
environment: its two end sites and its local sites, each with its position
(Angstrom, relative to the first end site), its allowed species, its role
(`"mobile"` or `"local"`) and the species it carries.

Make entries from an event and a state:

```python
entry = RuleBarrierModel.entry_from_event_state(event, state, {"barrier": 250.0})
model = RuleBarrierModel.from_exact_entries([entry], default_barrier=300.0)
```

An event matches an exact rule when its own environment has the same geometry
and the same species in any distance-preserving order of the sites. So one
entry covers every symmetry-equivalent hop (rotations, mirrors, glides) and
both orientations of the environment. Which way the hop goes is part of the
entry: the species on the two end sites say which end holds the mobile ion.

The matching is done once per event (when the simulation starts, or at the
first evaluation); during the run each rule lookup is one dictionary access.

Two entries with the same environment up to symmetry are rejected, so table
collisions show up when the model is built.

## Building From A Rule List

```python
rules = [
    {"name": "si_rich", "type": "count", "species": "Si", "min_count": 4, "barrier": 420.0},
    {"name": "open_env", "type": "count", "species": "X", "min_count": 3, "barrier": 260.0},
]
model = RuleBarrierModel(rules=rules, default_barrier=300.0)
```

## Rule Files From Before 0.5

- `state_count` and `species_count` rules are converted to `count` rules on
  load (`local_env` → `"local"`, `mobile_ion` → `"mobile"`; the binary aliases
  `occupied`/`vacant` become species indices 0/1). `site_species` is ignored:
  species come from the lattice structure.
- `pattern` rules, the `canonical`/`from`/`to` selectors and explicit site
  lists depend on the order or the absolute index of sites; loading them
  raises an error that says so.
- Exact entries keyed by absolute site indices (`mobile_site_indices`,
  `local_site_indices`, `occupations`) are not converted; regenerate them
  with `entry_from_event_state`.

## Loading And Saving

```python
model.to("model.json")
model = RuleBarrierModel.from_file("model.json")

from kmcpy.models import Model
model = Model.load("model.json")   # finds the class from the file
```

## Common Errors

`No barrier rule matched`
: Add a `default_barrier`, or add a rule that covers the event and occupation
  in the error message.

`... has the same environment as ... (up to symmetry)`
: Two exact entries describe equivalent environments. Keep one.

`pattern rules were removed in 0.5` / `rules keyed by absolute site indices`
: The rule file is from before 0.5; see above.
