# Workflow Overview

This tutorial follows the order of a kMCpy study. It teaches how the scientific
inputs are prepared before showing how those inputs are loaded into a run.

Every kMCpy simulation needs a small set of inputs:

- a lattice structure: a crystal structure containing every possible
  mobile-ion site, and a site mapping that defines what each site may hold
  (for example Na or a vacancy),
- an event library describing the allowed hops,
- a rate model,
- an initial occupation,
- run settings (temperature, number of passes, seed).

A [`Simulation`][kmcpy.simulator.simulation.Simulation] combines them; its run
returns a [`Results`][kmcpy.simulator.results.Results] with the transport
properties and their errors.

The common workflow is:

```text
structure or CIF + site_mapping
      |
      v
LatticeStructure (make_supercell)
      |
      +--> event library
      |
      +--> rate model branch
              |
              +--> RuleBarrierModel rules
              |
              +--> LocalClusterExpansion local environments -> NEB/calculated data -> fit
                    |
                    v
                 model file
      |
      v
Simulation (lattice structure, events, model, occupation, settings)
      |
      v
run -> Results (HDF5 file) -> analysis
```

There are two common model branches:

- **Local barrier branch**: write explicit barriers with
  [`RuleBarrierModel`][kmcpy.models.rule_barrier_model.RuleBarrierModel]. You do not need
  NEB enumeration or fitting unless you want exact local-environment rules from
  calculated barriers.
- **LCE branch**: build a
  [`LocalClusterExpansion`][kmcpy.models.local_cluster_expansion.LocalClusterExpansion], enumerate
  local environments, collect NEB or other target data, fit coefficients, then
  use the fitted model in kMC.

Read [Structure And Active Sites](structure.md), [Choose And Build A
Model](models.md), and [Build The Event Library](events.md) first. If you use
the LCE branch, continue through [Local Environments And NEB Data](local_environments_neb.md)
and [Fit A Local Cluster Expansion](lce_fitting.md) before running kMC. If you
use a local barrier model, you can skip directly to [Prepare Input And Run
kMC](run_kmc.md).

Advanced pages cover custom properties, custom models, advanced local barrier
rules, basis functions, local site order, and external-code adapters.
