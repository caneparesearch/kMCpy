"""Compiled rates of a ``RuleBarrierModel`` whose rules are constant and count rules.

``RuleBatchRates`` turns the model's ordered rules into arrays (one row per
rule) that the numba kernel ``rule_barrier_rates`` evaluates for many events
at once. The kernel gives the same barriers as the Python path (the first
matching rule, then ``default_properties``) and the same Arrhenius step
(``arrhenius_rate``, applied once per rule when the arrays are made, as
each rule has one barrier), so rates are identical either way. Models with
exact rules are evaluated in Python.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from kmcpy.event.hop import DEFAULT_HOP_STATE_CODES
from kmcpy.event.periodic import fill_event_sites
from kmcpy.models.base import CompiledRates
from kmcpy.models.lce_kernels import arrhenius_rate
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K

RULE_CONSTANT = 0
RULE_COUNT = 1
GROUP_CODES = {"mobile": 0, "local": 1, "all": 2}
GROUP_MOBILE, GROUP_LOCAL, GROUP_ALL = 0, 1, 2


@nb.njit(cache=True)
def _counted(species_match, rule, unit_of_site, occupations, site):
    return species_match[rule, unit_of_site[site], occupations[site]]


@nb.njit(cache=True)
def rule_barrier_rates(
    rates,
    event_indices,
    occupations,
    from_sites,
    to_sites,
    hop_codes,
    local_offsets,
    local_sites,
    template_unit_bases,
    template_offset_index,
    neighbor_cells,
    rule_kinds,
    rule_groups,
    rule_min_counts,
    rule_max_counts,
    rule_rates,
    species_match,
    unit_of_site,
):
    """Rates in Hz of ``RuleBarrierModel`` events (see the module docstring).

    Rule ``r`` is a constant (``rule_kinds[r] == RULE_CONSTANT``) or counts
    the sites of group ``rule_groups[r]`` whose state matches
    (``species_match[r, unit-cell site, state]``) and matches when the count
    is within ``rule_min_counts[r]..rule_max_counts[r]``; an allowed event
    gets the rate ``rule_rates[r]`` of its first matching rule. The last rule
    is a constant, so every event matches a rule. Local sites are
    ``local_sites[local_offsets[e]:local_offsets[e + 1]]``, or, when
    ``template_unit_bases`` has rows, columns ``2..`` of the event's
    ``PeriodicEventLayout`` template (see ``kmcpy.event.periodic``).
    """
    n_templates = template_unit_bases.shape[0]
    periodic = n_templates > 0
    reads_local = False  # whether a reachable rule counts local sites
    for rule in range(len(rule_kinds)):
        if rule_kinds[rule] == RULE_CONSTANT:
            break
        if rule_groups[rule] != GROUP_MOBILE:
            reads_local = True
    for position in range(len(event_indices)):
        event = event_indices[position]
        start = from_sites[event]
        end = to_sites[event]
        start_occ = occupations[start]
        end_occ = occupations[end]
        if not (
            (start_occ == hop_codes[event, 0] and end_occ == hop_codes[event, 1])
            or (start_occ == hop_codes[event, 2] and end_occ == hop_codes[event, 3])
        ):
            rates[position] = 0.0
            continue
        matched = len(rule_kinds) - 1
        if periodic and reads_local:
            cell = event // n_templates
            template = event - cell * n_templates
            first_local = 2
            stop_local = template_unit_bases.shape[1]
        else:
            cell = 0
            template = 0
            first_local = local_offsets[event]
            stop_local = local_offsets[event + 1]
        for rule in range(len(rule_kinds)):
            if rule_kinds[rule] == RULE_CONSTANT:
                matched = rule
                break
            group = rule_groups[rule]
            count = 0
            if group != GROUP_LOCAL:
                count += _counted(species_match, rule, unit_of_site, occupations, start)
                count += _counted(species_match, rule, unit_of_site, occupations, end)
            if group != GROUP_MOBILE:
                for offset in range(first_local, stop_local):
                    if periodic:
                        site = template_unit_bases[template, offset] + neighbor_cells[
                            cell, template_offset_index[template, offset]
                        ]
                    else:
                        site = local_sites[offset]
                    if group == GROUP_ALL and (site == start or site == end):
                        continue  # "all" counts each site once
                    count += _counted(species_match, rule, unit_of_site, occupations, site)
            if rule_min_counts[rule] <= count <= rule_max_counts[rule]:
                matched = rule
                break
        rates[position] = rule_rates[matched]


@nb.njit(cache=True)
def _local_sites_are_distinct(events, site_buffer, local_offsets, local_sites, unit_bases, offset_index, neighbor_cells):
    """Whether none of ``events`` lists a local site twice (``"all"`` then counts sites as the Python path)."""
    for event in events:
        count = fill_event_sites(site_buffer, event, local_offsets, local_sites, unit_bases, offset_index, neighbor_cells)
        for first in range(count):
            for second in range(first + 1, count):
                if site_buffer[first] == site_buffer[second]:
                    return False
    return True


class RuleBatchRates:
    """The rule arrays of one ``RuleBarrierModel`` for one event library and lattice.

    ``build`` returns ``None`` when the model cannot be compiled: it has exact
    rules, a rule without the barrier property, or no rule that always
    matches (then an unmatched event must raise, as in Python).
    """

    def __init__(self, model, event_library, lattice_structure, events, key, rule_arrays):
        self.model = model
        self.events = events
        self.key = key
        mobile = event_library.mobile_site_indices
        self.from_sites = np.ascontiguousarray(mobile[:, 0])
        self.to_sites = np.ascontiguousarray(mobile[:, 1])
        self.hop_codes = (
            event_library.hop_codes
            if event_library.hop_codes is not None
            else np.tile(np.asarray(DEFAULT_HOP_STATE_CODES, dtype=np.int8), (len(event_library), 1))
        )
        self.site_source = event_library.site_source()
        self.rule_arrays = rule_arrays

    @staticmethod
    def model_key(model, lattice_structure) -> tuple:
        """What the rule arrays are built from (the rules and site order are compared by identity)."""
        default = model.default_properties
        return (
            model._plan,
            tuple(sorted(default.items())) if default is not None else None,
            model.probability_property,
            lattice_structure.active_site_order,
        )

    @classmethod
    def build(cls, model, *, event_library, lattice_structure):
        if event_library is None or lattice_structure is None or lattice_structure.active_site_order is None:
            return None
        rule_arrays = cls._rule_arrays(model, lattice_structure)
        if rule_arrays is None:
            return None
        buffer = np.empty(max(event_library.max_local_sites(), 1), dtype=np.int64)
        if not _local_sites_are_distinct(event_library.representative_events(), buffer, *event_library.site_source()):
            return None
        return cls(
            model, event_library, lattice_structure, event_library.events,
            cls.model_key(model, lattice_structure), rule_arrays,
        )

    @staticmethod
    def _rule_arrays(model, lattice_structure):
        """``(kinds, groups, min_counts, max_counts, barriers, species_match, unit_of_site)``, or ``None``."""
        name = model.probability_property
        kinds, groups, low, high, barriers, tables = [], [], [], [], [], []
        always = False
        for item in model._plan:
            if getattr(item, "type", None) not in ("constant", "count"):
                return None  # an exact table
            if name not in item.properties:
                return None
            barriers.append(float(item.properties[name]))
            if item.type == "constant":
                kinds.append(RULE_CONSTANT)
                groups.append(0)
                low.append(0)
                high.append(0)
                tables.append(None)
                always = True
                break  # later rules are never reached
            kinds.append(RULE_COUNT)
            groups.append(GROUP_CODES[item.sites])
            info = np.iinfo(np.int64)
            low.append(item.count if item.count is not None else (item.min_count if item.min_count is not None else info.min))
            high.append(item.count if item.count is not None else (item.max_count if item.max_count is not None else info.max))
            tables.append(model._species_table(item, lattice_structure)[1])
        if not always:
            if model.default_properties is None or name not in model.default_properties:
                return None
            kinds.append(RULE_CONSTANT)
            groups.append(0)
            low.append(0)
            high.append(0)
            barriers.append(float(model.default_properties[name]))
            tables.append(None)
        order = lattice_structure.active_site_order
        allowed = order.allowed_species_by_primitive_site
        n_states = max([len(species) for species in allowed] + [1])
        species_match = np.zeros((len(kinds), len(allowed), n_states), dtype=np.int64)
        for rule, matching in enumerate(tables):
            if matching is None:
                continue
            for unit, states in enumerate(matching):
                for state in states:
                    species_match[rule, unit, state] = 1
        return (
            np.asarray(kinds, dtype=np.int64),
            np.asarray(groups, dtype=np.int64),
            np.asarray(low, dtype=np.int64),
            np.asarray(high, dtype=np.int64),
            np.asarray(barriers, dtype=np.float64),
            species_match,
            np.asarray(order.active_to_primitive, dtype=np.int64),
        )

    def can_evaluate(self, model, events, state) -> bool:
        if events is not self.events or state is None:
            return False
        plan, default, name, order = self.model_key(model, state.lattice_structure)
        return plan is self.key[0] and order is self.key[3] and (default, name) == self.key[1:3]

    def compiled_rates(self, settings, state) -> CompiledRates:
        kinds, groups, low, high, barriers, species_match, unit_of_site = self.rule_arrays
        attempt_frequency = float(settings.attempt_frequency)
        k_times_temperature = float(BOLTZMANN_CONSTANT_MEV_PER_K * settings.temperature)
        rule_rates = np.array(
            [arrhenius_rate(attempt_frequency, barrier, k_times_temperature) for barrier in barriers],
            dtype=np.float64,
        )
        arguments = (
            self.from_sites,
            self.to_sites,
            self.hop_codes,
            *self.site_source,
            kinds, groups, low, high, rule_rates, species_match, unit_of_site,
        )
        return CompiledRates(rule_barrier_rates, arguments, state.occupations, lambda state: None)

    def compute(self, *, event_indices, settings, state) -> np.ndarray:
        kernel, arguments, occupations, _ = self.compiled_rates(settings, state)
        rates = np.empty(len(event_indices), dtype=np.float64)
        kernel(rates, np.asarray(event_indices, dtype=np.int64), occupations, *arguments)
        return rates
