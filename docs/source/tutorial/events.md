# Build The Event Library

The event library lists the allowed hops: the two end sites of each event
and its local sites, the sites whose occupation the rate may depend on.
Events refer to the active sites of a
[`LatticeStructure`](structure.md), so build it after the `site_mapping` and
the supercell are fixed.

## Generate Events

[`HopEvents`][kmcpy.event.generators.HopEvents] is the event slot of a
[`Simulation`](run_kmc.md). Usually it is passed as it is, and the events are
generated when the simulation runs:

```python
import kmcpy

lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif",
    site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
    primitive=True,
)
lattice.make_supercell((3, 3, 3))

events = kmcpy.HopEvents(cutoff=4.0)    # Angstrom
```

`HopEvents` picks the hops in one of three ways:

- `HopEvents(cutoff=4.0)`: every site of the mobile species hops to its
  neighbors within `cutoff` that can hold it; the local environment is the
  sphere of radius `cutoff` around the start site.
- `HopEvents(cutoff=4.0, site="Na1")`: only hops that start on `Na1` sites.
- `HopEvents(cutoff=4.0, hop=("Na1", "Na2"))`: one event per Na1-Na2 hop,
  with an environment centered on the hop (the sites within `cutoff` of
  either end). Every hop lists its sites in the same order relative to the
  hop direction, so one set of coefficients covers all hops.

`cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 5.0}` sets a radius per pair
of species instead of one `cutoff`. The mobile species is the species with a
vacancy state in the site mapping; pass `mobile_species=["Na"]` if there is
more than one.

The local environment must match the model: an
[`LCEBarrierModel`](lce_fitting.md) is built for one environment (`site=` or
`hop=` and a cutoff), and a model from `LCEBarrierModel.build` brings its own
`HopEvents`, so the `events` slot can be left out.

## Save And Reuse An Event Library

`generate` returns an [`EventLibrary`][kmcpy.event.base.EventLibrary]. Store
it when generation takes long (large cells) or to use the same events in
several runs:

```python
event_lib = kmcpy.HopEvents(cutoff=4.0, site="Na1").generate(lattice)
print(len(event_lib), "events")
print(event_lib.mobile_site_indices[:3])    # end sites (active-site indices)

event_lib.to("events.json")

from kmcpy.event import EventLibrary
event_lib = EventLibrary.from_file("events.json")
```

The file stores the events (as unit-cell templates when the supercell is
large enough, else as arrays) and the active-site order they were made for. Loading it into a simulation with a different lattice structure (other
`site_mapping`, supercell or primitive setting) raises an error instead of
running with mismatched sites.

## Dependencies

Two events are dependent if accepting one can change the rate of the other:
they share an end site, or one's end site is a local site of the other. The
simulator computes the dependencies once when it starts, from the events'
sites and any extra sites the model uses, so after a hop it updates only the
affected rates. They are not stored in the event file.

## Checks

- The number of events and their end sites (`event_lib.mobile_site_indices`)
  match the hop network you expect; `site=` or `hop=` restricts it.
- The cell must be large enough: a site may not hop to its own periodic
  image, and no site may appear twice in one local environment. kMCpy raises
  an error (`The cell is too small ...`) otherwise; use a larger
  `make_supercell(...)`.
- `site=` and `hop=` take CIF labels; `lattice.as_structure()` shows the
  labels of the sites.

Next:

- rule-based barriers: [Prepare Input And Run kMC](run_kmc.md);
- cluster expansion: [Local Environments And NEB Data](local_environments_neb.md).
