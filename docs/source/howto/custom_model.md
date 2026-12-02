# Write A Custom Model

Most users should start with `RuleBarrierModel`, `LocalClusterExpansion`, or
`ExternalDeltaEModel`. Write a custom model only when those do not represent the
scientific quantity you need.

## Which Base Class

kMCpy models come in three kinds, all in `kmcpy.models`:

| Base class | You implement | It gives |
|---|---|---|
| [`BarrierModel`][kmcpy.models.base.BarrierModel] | `compute_barriers` (meV) | rates from the Arrhenius law, `nu exp(-E / kT)` |
| [`RateModel`][kmcpy.models.base.RateModel] | `compute_rates` (Hz) | rates directly, for rates that do not come from a barrier |
| [`PropertyModel`][kmcpy.models.base.PropertyModel] | `predict` (e.g. meV) | one number per event, e.g. a part of a `LCEBarrierModel` |

A simulation runs on a `RateModel`; a `BarrierModel` is one. All three share
[`Model`][kmcpy.models.base.Model]: serialization, model files and the
optional state hooks.

## What A Simulation Needs

The required method is batched: it gets the run's events and the indices of
the events to evaluate, and returns one value per index.

```python
compute_barriers(events=events, event_indices=event_indices, settings=settings, state=state)  # BarrierModel, meV
compute_rates(events=events, event_indices=event_indices, settings=settings, state=state)     # RateModel, Hz
```

- `events[i]` is an event; `event.mobile_site_indices` are its two end sites
  and `event.local_site_indices` the other sites around it.
- `event_indices` are numbers in the run's events, so a model can keep arrays
  per event (built in `initialize_state`) and index them.
- `state.occupations` is the species index of every active site (an `int8`
  array, changed in place as events happen);
  `state.lattice_structure` is the simulated lattice.
- `settings` is the run's `SimulationSettings` (`temperature` in K,
  `attempt_frequency` in Hz, ...).

The simulation calls it once for all events, then after every step for the
events whose sites changed. `BarrierModel` calls `compute_barriers` only for
events that can happen from the current occupation and gives the others rate
0. `compute_rate(event=..., settings=..., state=...)` gives one event's rate;
by default it calls `compute_rates` with that event as `events=[event]`, so a
model that indexes its own per-event arrays should override it too.

## Minimal Example

```python
import numpy as np

from kmcpy.models import BarrierModel


class ConstantBarrierModel(BarrierModel):
    def __init__(self, barrier_mev, name="ConstantBarrierModel"):
        super().__init__(name=name)
        self.barrier_mev = float(barrier_mev)

    def compute_barriers(self, *, events, event_indices, settings, state):
        return np.full(len(event_indices), self.barrier_mev)

    def as_dict(self):
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "barrier_mev": self.barrier_mev,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(barrier_mev=data["barrier_mev"], name=data.get("name", "ConstantBarrierModel"))
```

Pass it as `model=` of a `Simulation`. Register it with
`@kmcpy.register_model("my_model")` to load model files by type name.

## Optional Hooks

Stateful models can implement:

```python
initialize_state(state=state, event_library=event_library, settings=settings)
apply_event(event=event, state=state)
extra_sites(event_library)
```

- `initialize_state` runs once before the first rates: build caches here
  (the lattice is `state.lattice_structure`), not in every rate evaluation.
- `apply_event` runs after each accepted event, which is already applied to
  `state`: update only the changed sites.
- `extra_sites` returns, per event, the sites its value depends on beyond
  its own end sites and `local_site_indices` (e.g. for a long-ranged energy
  model), so the simulation refreshes its rate when one of them changes.
  The default (`None`) means none.

The hooks receive no pymatgen structures or other lattice objects as
arguments, so the same contract also fits models that are not on a lattice.

For the largest speedup, a `RateModel` can also return its rates as a numba
kernel from `compiled_rates(events=..., settings=..., state=...)` (see
`kmcpy.models.base.CompiledRates`; experimental). KMC then runs whole
stretches of steps in compiled code and only returns to Python at the end of
a pass or when a property is due; `apply_event` is not called for those
steps. A stretch that would be a single step (for example, when a property is
sampled every step) runs in Python instead, where it is faster, so a model
with a kernel must still give the same rates through `compute_rates` and
`apply_event`. `LCEBarrierModel` provides one, which makes its steps about
30x faster. Models without a kernel, including `RuleBarrierModel`, run step
by step in Python with the same results.

## Serialization

kMCpy follows Monty-style serialization:

- `as_dict()` returns structured data,
- `from_dict(...)` restores the object,
- `to("model.json")` writes the model,
- `kmcpy.models.Model.load("model.json")` loads a model file of any
  registered type.

For reusable public models, add tests that cover serialization, rates, and a
short `Simulation(...).run()`.
