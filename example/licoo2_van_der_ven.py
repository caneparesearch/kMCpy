#!/usr/bin/env python3
"""Li diffusion in O3 LixCoO2 after Van der Ven et al., PRB 64, 184307 (2001).

A Li ion hops between neighboring octahedral sites A and B of a Li plane.
C1 and C2 are the two Li sites next to both A and B. The mechanism depends on
them (Sec. III A of the paper):

- both occupied: oxygen dumbbell hop (ODH), two end points (A, B), and a
  constant kinetically resolved barrier of 830 meV;
- C_i vacant: tetrahedral site hop (TSH) through the tetrahedral site of the
  triangle (A, B, C_i), with three end points (A, B, C_i). If both are
  vacant, the two TSH paths add.

For a hop starting at A with end points e_1..e_n (Eq. 15),

    barrier = E_KRA + (E_e1 + ... + E_en) / n - E_A,

where E_e is the energy with the ion on end point e and the other end
points vacant. The TSH E_KRA is the local cluster expansion of Fig. 7
(sigma = +1 for Li, -1 for a vacancy, as in the paper). The end-point
energies come from a cluster expansion of the configurational energy
(Ref. 19 of the paper, PRB 58, 2975 (1998)); its ECIs are not included here,
so ``energy_ecis`` defaults to no interactions until they are filled in.

Run from a source checkout::

    uv run python example/licoo2_van_der_ven.py
"""

from __future__ import annotations

from pathlib import Path

import numba
import numpy as np
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.structure import Occupation
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K

A_HEX, C_HEX = 2.816, 14.05  # O3 LiCoO2 hexagonal cell, Angstrom

# Fig. 7: TSH kinetically resolved barrier, meV. Clusters around the
# tetrahedral site (the center of the end-point triangle, lattice spacing a):
# the 3 sites 1.155 a away (just outside each edge), the 6 sites 1.528 a
# away, the 3 nearest-neighbor pairs among those 6, and the 3 straight
# triplets formed by an edge site and its two neighbors in that shell.
TSH_KECI = {"empty": 411.3, "edge": -14.9, "outer": -26.5, "outer_pair": 15.2, "triplet": -10.5}
ODH_KRA = 830.0  # meV, the dilute-vacancy ODH barrier


def licoo2_lattice() -> kmcpy.LatticeStructure:
    structure = Structure.from_spacegroup(
        "R-3m", Lattice.hexagonal(A_HEX, C_HEX), ["Li", "Co", "O"], [[0, 0, 0.5], [0, 0, 0], [0, 0, 0.2396]]
    )
    return kmcpy.LatticeStructure(structure, {"Li": ["Li", "X"]})


class LiCoO2HopModel(kmcpy.BaseModel):
    """ODH/TSH rates for Li-Li hops in a Li plane of O3 LixCoO2.

    Args:
        energy_ecis: Configurational-energy ECIs (meV) of pair and triplet
            clusters of Li sites, keyed by the cluster's sorted edge lengths
            in Angstrom, e.g. ``{(2.816,): -..., (2.816, 2.816, 2.816): ...}``.
            The empty and point terms do not change when an ion hops.
        tsh_keci, odh_kra: The TSH local cluster expansion (Fig. 7) and the
            constant ODH barrier, meV.
    """

    def __init__(self, energy_ecis=None, tsh_keci=None, odh_kra: float = ODH_KRA, name=None):
        super().__init__(name=name)
        self.energy_ecis = {tuple(float(d) for d in key): float(v) for key, v in (energy_ecis or {}).items()}
        self.tsh_keci = dict(TSH_KECI if tsh_keci is None else tsh_keci)
        self.odh_kra = float(odh_kra)

    # -- setup -------------------------------------------------------------

    def initialize_state(self, *, simulation_state, event_lib=None, active_site_order=None, **_):
        active = active_site_order.active_structure()
        self._event_index = {id(event): i for i, event in enumerate(event_lib.events)}
        self._hops = _hop_geometry(active, event_lib.events)
        self._energy = _energy_clusters(active, self.energy_ecis)

    def rate_sites(self, event_lib):
        """An event's rate uses its triangles' sites and their energy neighbors."""
        ends, kra_sites = self._hops["ends"], self._hops["kra_sites"]
        neighbors = self._energy["neighbors"]
        sites = []
        for e in range(len(event_lib.events)):
            used = set(ends[e].tolist()) | set(kra_sites[e].ravel().tolist())
            for site in ends[e]:
                used |= set(neighbors[site].tolist())
            used.discard(-1)
            sites.append(sorted(used))
        return sites

    # -- rates -------------------------------------------------------------

    def compute_probability(self, *, event, runtime_config, simulation_state):
        return self.compute_probabilities(
            events=None, event_indices=[self._event_index[id(event)]],
            runtime_config=runtime_config, simulation_state=simulation_state,
        )[0]

    def compute_probabilities(self, *, events, event_indices, runtime_config, simulation_state):
        sigma = 1 - 2 * np.asarray(simulation_state.occupations, dtype=np.int64)  # Li +1, vacancy -1
        k = self.tsh_keci
        return _rates(
            np.asarray(event_indices, dtype=np.int64), sigma,
            self._hops["ends"], self._hops["edge"], self._hops["outer"], self._hops["pairs"], self._hops["triplets"],
            self._energy["pair_sites"], self._energy["pair_ecis"], self._energy["triplet_sites"], self._energy["triplet_ecis"],
            k["empty"], k["edge"], k["outer"], k["outer_pair"], k["triplet"], self.odh_kra,
            BOLTZMANN_CONSTANT_MEV_PER_K * runtime_config.temperature, runtime_config.attempt_frequency,
        )

    def barrier(self, event, simulation_state, temperature: float = 300.0) -> float:
        """Effective barrier (meV) of an event: -kT ln(rate / attempt frequency)."""
        from types import SimpleNamespace

        config = SimpleNamespace(temperature=temperature, attempt_frequency=1.0)
        rate = self.compute_probability(event=event, runtime_config=config, simulation_state=simulation_state)
        return -BOLTZMANN_CONSTANT_MEV_PER_K * temperature * np.log(rate)

    def as_dict(self):
        return {
            "@module": type(self).__module__, "@class": type(self).__name__,
            "energy_ecis": [[list(key), value] for key, value in self.energy_ecis.items()],
            "tsh_keci": self.tsh_keci, "odh_kra": self.odh_kra,
        }

    @classmethod
    def from_dict(cls, d):
        return cls({tuple(key): value for key, value in d["energy_ecis"]}, d["tsh_keci"], d["odh_kra"])


# -- geometry ------------------------------------------------------------------


def _same_plane(origin, neighbors, tol=0.5):
    return [n for n in neighbors if abs(n.coords[2] - origin[2]) < tol]


def _hop_geometry(active: Structure, events) -> dict:
    """Per event: A, B, C1, C2 and, per triangle, the Fig. 7 cluster sites."""
    a = A_HEX
    n = len(events)
    ends = np.full((n, 4), -1, dtype=np.int64)
    edge = np.full((n, 2, 3), -1, dtype=np.int64)
    outer = np.full((n, 2, 6), -1, dtype=np.int64)
    pairs = np.full((n, 2, 3, 2), -1, dtype=np.int64)
    triplets = np.full((n, 2, 3, 3), -1, dtype=np.int64)
    for e, event in enumerate(events):
        start, end = (int(i) for i in event.mobile_ion_indices)
        near_start = {nb.index for nb in active.get_neighbors(active[start], a + 0.1)}
        near_end = {nb.index for nb in active.get_neighbors(active[end], a + 0.1)}
        third = sorted(near_start & near_end)
        assert len(third) == 2, f"hop {start}-{end} is not an in-plane nearest-neighbor hop"
        ends[e] = [start, end, *third]
        for t, c in enumerate(third):
            # Triangle center from the nearest images of B and C around A.
            points = [active[start].coords]
            for other in (end, c):
                _, image = active[start].distance_and_image(active[other])
                points.append(active.lattice.get_cartesian_coords(active[other].frac_coords + image))
            center = np.mean(points, axis=0)
            sites = _same_plane(center, active.get_sites_in_sphere(center, 1.6 * a))
            by_shell = {round(np.linalg.norm(s.coords - center) / a, 2): [] for s in sites}
            for s in sites:
                by_shell[round(np.linalg.norm(s.coords - center) / a, 2)].append(s)
            edge_sites, outer_sites = by_shell[1.15], by_shell[1.53]
            assert len(edge_sites) == 3 and len(outer_sites) == 6
            edge[e, t] = [s.index for s in edge_sites]
            outer[e, t] = [s.index for s in outer_sites]
            close = lambda p, q: abs(np.linalg.norm(p.coords - q.coords) - a) < 0.05  # noqa: E731
            outer_pairs = [(p.index, q.index) for i, p in enumerate(outer_sites) for q in outer_sites[i + 1:] if close(p, q)]
            assert len(outer_pairs) == 3
            pairs[e, t] = outer_pairs
            for i, s in enumerate(edge_sites):
                neighbors = [q.index for q in outer_sites if close(s, q)]
                assert len(neighbors) == 2
                triplets[e, t, i] = [s.index, *neighbors]
    kra_sites = np.concatenate([edge.reshape(n, -1), outer.reshape(n, -1)], axis=1)
    return {"ends": ends, "edge": edge, "outer": outer, "pairs": pairs, "triplets": triplets, "kra_sites": kra_sites}


def _energy_clusters(active: Structure, ecis: dict) -> dict:
    """For each site, the pair and triplet clusters containing it, with their ECIs."""
    n = len(active)
    pair_lists = [[] for _ in range(n)]
    triplet_lists = [[] for _ in range(n)]
    pair_ecis = {key[0]: v for key, v in ecis.items() if len(key) == 1}
    triplet_ecis = {key: v for key, v in ecis.items() if len(key) == 3}
    radius = max([d for key in ecis for d in key], default=0.0) + 0.05
    for i in range(n):
        neighbors = active.get_neighbors(active[i], radius) if radius > 0.05 else []
        for nb in neighbors:
            for d, v in pair_ecis.items():
                if abs(nb.nn_distance - d) < 0.05:
                    pair_lists[i].append((nb.index, v))
        for x, p in enumerate(neighbors):
            for q in neighbors[x + 1:]:
                lengths = tuple(sorted((p.nn_distance, q.nn_distance, float(np.linalg.norm(p.coords - q.coords)))))
                for key, v in triplet_ecis.items():
                    if np.allclose(lengths, sorted(key), atol=0.05):
                        triplet_lists[i].append((p.index, q.index, v))
    width_p = max([len(x) for x in pair_lists], default=0) or 1
    width_t = max([len(x) for x in triplet_lists], default=0) or 1
    pair_sites = np.full((n, width_p), -1, dtype=np.int64)
    pair_v = np.zeros((n, width_p))
    triplet_sites = np.full((n, width_t, 2), -1, dtype=np.int64)
    triplet_v = np.zeros((n, width_t))
    for i in range(n):
        for j, (k, v) in enumerate(pair_lists[i]):
            pair_sites[i, j], pair_v[i, j] = k, v
        for j, (k, m, v) in enumerate(triplet_lists[i]):
            triplet_sites[i, j], triplet_v[i, j] = (k, m), v
    neighbors = np.concatenate([pair_sites, triplet_sites.reshape(n, -1)], axis=1)
    return {"pair_sites": pair_sites, "pair_ecis": pair_v, "triplet_sites": triplet_sites,
            "triplet_ecis": triplet_v, "neighbors": neighbors}


# -- kernels -------------------------------------------------------------------


@numba.njit(cache=True)
def _move_energy(sigma, i, j, pair_sites, pair_ecis, triplet_sites, triplet_ecis):
    """E(ion moved from i to vacant j) - E(now), meV."""
    delta = 0.0
    for site, other, sign in ((i, j, -1), (j, i, 1)):
        # sigma[site] goes from -sign to sign; terms with both i and j are
        # counted only from i (and a pair i-j does not change).
        for x in range(pair_sites.shape[1]):
            k = pair_sites[site, x]
            if k < 0:
                break
            if k == other:
                continue
            delta += pair_ecis[site, x] * 2 * sign * sigma[k]
        for x in range(triplet_sites.shape[1]):
            k = triplet_sites[site, x, 0]
            if k < 0:
                break
            m = triplet_sites[site, x, 1]
            if sign == 1 and (k == other or m == other):
                continue
            sk = -sigma[k] if k == other else sigma[k]
            sm = -sigma[m] if m == other else sigma[m]
            delta += triplet_ecis[site, x] * (sign * sk * sm - (-sign) * sigma[k] * sigma[m])
    return delta


@numba.njit(cache=True)
def _rates(indices, sigma, ends, edge, outer, pairs, triplets, pair_sites, pair_ecis, triplet_sites, triplet_ecis,
           k0, k_edge, k_outer, k_pair, k_triplet, odh_kra, kt, attempt_frequency):
    out = np.zeros(len(indices))
    for n in range(len(indices)):
        e = indices[n]
        a, b = ends[e, 0], ends[e, 1]
        if sigma[a] == 1 and sigma[b] == -1:
            start, end = a, b
        elif sigma[b] == 1 and sigma[a] == -1:
            start, end = b, a
        else:
            continue
        hop = _move_energy(sigma, start, end, pair_sites, pair_ecis, triplet_sites, triplet_ecis)
        rate = 0.0
        tsh = False
        for t in range(2):
            c = ends[e, 2 + t]
            if sigma[c] != -1:
                continue
            tsh = True
            kra = k0
            for x in range(3):
                kra += k_edge * sigma[edge[e, t, x]]
                kra += k_pair * sigma[pairs[e, t, x, 0]] * sigma[pairs[e, t, x, 1]]
                kra += k_triplet * sigma[triplets[e, t, x, 0]] * sigma[triplets[e, t, x, 1]] * sigma[triplets[e, t, x, 2]]
            for x in range(6):
                kra += k_outer * sigma[outer[e, t, x]]
            to_c = _move_energy(sigma, start, c, pair_sites, pair_ecis, triplet_sites, triplet_ecis)
            rate += np.exp(-(kra + (hop + to_c) / 3.0) / kt)
        if not tsh:
            rate = np.exp(-(odh_kra + hop / 2.0) / kt)
        out[n] = attempt_frequency * rate
    return out


# -- run -----------------------------------------------------------------------


def self_check(model, supercell, events, seed: int = 0, temperature: float = 300.0) -> None:
    """Detailed balance: rate(A->B) / rate(B->A) = exp(-(E_B - E_A) / kT) for every hop."""
    from types import SimpleNamespace

    from kmcpy.structure.state import SimulationState

    rng = np.random.default_rng(seed)
    config = SimpleNamespace(temperature=temperature, attempt_frequency=1e13)
    kt = BOLTZMANN_CONSTANT_MEV_PER_K * temperature
    occupations = rng.integers(0, 2, supercell.n_active_sites)
    state = lambda values: SimulationState(Occupation(supercell, values))  # noqa: E731
    model.initialize_state(simulation_state=state(occupations), event_lib=events,
                           active_site_order=supercell.active_site_order)
    checked = 0
    for event in events.events:
        a, b = event.mobile_ion_indices
        occupations[a], occupations[b] = 0, 1
        forward = model.compute_probability(event=event, runtime_config=config, simulation_state=state(occupations))
        sigma = 1 - 2 * np.asarray(occupations)
        hop = _move_energy(sigma, a, b, model._energy["pair_sites"], model._energy["pair_ecis"],
                           model._energy["triplet_sites"], model._energy["triplet_ecis"])
        occupations[a], occupations[b] = 1, 0
        backward = model.compute_probability(event=event, runtime_config=config, simulation_state=state(occupations))
        assert np.isclose(forward / backward, np.exp(-hop / kt), rtol=1e-9), (event, forward, backward, hop)
        checked += 1
    print(f"detailed balance holds for {checked} hops")


def main(output_dir: str | Path | None = None, shape=(8, 8, 1), compositions=(0.4, 0.6, 0.8),
         temperatures=(300.0, 400.0), kmc_passes: int = 200, equilibration_passes: int = 50, energy_ecis=None):
    lattice = licoo2_lattice()
    label = lattice.template_structure[0].properties["label"]
    supercell = lattice.make_supercell(shape, in_place=False)
    events = kmcpy.HopEvents(cutoff=A_HEX + 0.1, hop=(label, label)).generate(supercell)
    model = LiCoO2HopModel(energy_ecis)
    if not model.energy_ecis:
        print("note: no configurational-energy ECIs given (Ref. 19); end points all have the same energy")
    self_check(model, supercell, events)
    print(f"{'T (K)':>6} {'x':>5} {'D_J (cm2/s)':>12} {'D* (cm2/s)':>12}")
    for temperature in temperatures:
        for x in compositions:
            output = None if output_dir is None else Path(output_dir) / f"T{temperature:.0f}_x{x:.2f}.h5"
            results = kmcpy.Simulation(
                supercell, events=events, model=model,
                occupation=Occupation.random(supercell, {"Li": x}, seed=1),
                temperature=temperature, attempt_frequency=1e13, dimension=2,
                mobile_charge=1.0, mobile_species="Li",
                kmc_passes=kmc_passes, equilibration_passes=equilibration_passes, random_seed=1,
            ).run(output=output)
            print(f"{temperature:6.0f} {x:5.2f} {results.jump_diffusivity:12.3e} {results.tracer_diffusivity:12.3e}")


if __name__ == "__main__":
    main()
