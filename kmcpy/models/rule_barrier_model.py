#!/usr/bin/env python
"""Barriers of KMC events from ordered rules.

``RuleBarrierModel`` is the lightweight alternative to fitting a local cluster
expansion, for barriers that can be written as a few ordered rules:

* ``constant``: one barrier for every hop (usually ``default_barrier``);
* ``count``: how many sites around the hop carry a species;
* ``exact``: a tabulated local environment (geometry and species), matched
  in any symmetry-equivalent order.

Rules only use quantities that do not depend on how the local sites are
ordered: an environment with a rotation axis or a mirror has several equally
valid orders, and a rule must give the same barrier for all of them. Species
are named (``"Na"``, ``"X"`` for a vacancy) and looked up through each site's
allowed species; an integer is a species index (advanced). The first matching
rule supplies the selected property, usually ``barrier`` in meV; if none
matches, ``default_properties`` are used. ``compute_rates`` returns rates in
Hz from the temperature (K) and attempt frequency (Hz).

Minimal setup::

    from kmcpy.models import RuleBarrierModel

    model = RuleBarrierModel.constant_barrier(300.0)
    model.to("model.json")

Rule-based setup::

    model = RuleBarrierModel(default_barrier=300.0)
    model.add_count_rule(name="crowded", species="Na", sites="local", min_count=3, barrier=450.0)

The saved ``model.json`` can be the ``model`` of a simulation (``model:
model.json`` in an input file).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from kmcpy.event import Event, EventLibrary
from kmcpy.models.base import BarrierModel, CompiledRates
from kmcpy.models.rule_barrier_rates import RuleBatchRates
from kmcpy.structure.cluster import Cluster, ClusterMatcher
from kmcpy.structure.species import normalize_species, species_equivalent
from kmcpy.structure.state import SimulationState

logger = logging.getLogger(__name__)


RULE_TYPES = ("constant", "count", "exact")
SITE_SELECTORS = ("local", "mobile", "all")
COUNT_KEYS = ("count", "min_count", "max_count")
# Distances (Angstrom) of two environments that are the same geometry.
ENVIRONMENT_RTOL = 1e-3
ENVIRONMENT_ATOL = 1e-2

# Count-rule spellings before 0.5.
_LEGACY_SITE_SELECTORS = {"local_env": "local", "mobile_ion": "mobile"}
_LEGACY_STATE_ALIASES = {
    "occupied": 0, "match": 0, "template": 0,
    "vacant": 1, "vacancy": 1, "mismatch": 1, "other": 1,
}


def _normalize_properties(properties: Any) -> dict[str, float]:
    if not isinstance(properties, dict) or not properties:
        raise ValueError("'properties' must be a non-empty object")
    normalized: dict[str, float] = {}
    for key, value in properties.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Property names must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Property '{key}' must be a numeric value")
        normalized[key] = float(value)
    return normalized


def _species_list(value: Any, field: str) -> tuple[str | int, ...]:
    """Species names or nonnegative species indices, as a tuple."""
    values = [value] if isinstance(value, (str, int)) and not isinstance(value, bool) else value
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"'{field}' must be a species name, a species index or a non-empty list of them")
    normalized: list[str | int] = []
    for item in values:
        if isinstance(item, str) and item.strip():
            normalized.append(item.strip())
        elif isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            normalized.append(int(item))
        else:
            raise ValueError(f"'{field}' entries must be species names or nonnegative species indices")
    return tuple(normalized)


def _same_species(left: str, right: str) -> bool:
    return species_equivalent(normalize_species(left), normalize_species(right))


@dataclass(frozen=True)
class EnvironmentSite:
    """One site of an exact rule's environment.

    ``coords`` is the Cartesian position (Angstrom) relative to the first
    site; ``allowed_species`` are the site's allowed species (sites only
    match sites with the same ones); ``role`` is ``"mobile"`` (an end of the
    hop) or ``"local"``; ``species`` is the species the site carries.
    """

    coords: tuple[float, float, float]
    allowed_species: tuple[str, ...]
    role: str
    species: str

    def __post_init__(self) -> None:
        if len(self.coords) != 3:
            raise ValueError("Environment site 'coords' must have three numbers")
        if self.role not in ("mobile", "local"):
            raise ValueError("Environment site 'role' must be 'mobile' or 'local'")
        if not self.allowed_species:
            raise ValueError("Environment site 'allowed_species' must be non-empty")
        if self.state_index is None:
            raise ValueError(
                f"Environment site species {self.species!r} is not one of its "
                f"allowed species {list(self.allowed_species)}"
            )

    @property
    def state_index(self) -> int | None:
        """Index of ``species`` among ``allowed_species`` (the occupation value)."""
        for index, allowed in enumerate(self.allowed_species):
            if _same_species(self.species, allowed):
                return index
        return None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvironmentSite":
        if not isinstance(data, dict):
            raise TypeError("Each 'environment' entry must be a dictionary")
        missing = [key for key in ("coords", "allowed_species", "role", "species") if key not in data]
        if missing:
            raise ValueError(f"Environment site is missing {missing}")
        return cls(
            coords=tuple(float(value) for value in data["coords"]),
            allowed_species=tuple(str(value) for value in data["allowed_species"]),
            role=str(data["role"]),
            species=str(data["species"]),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "coords": [round(value, 6) for value in self.coords],
            "allowed_species": list(self.allowed_species),
            "role": self.role,
            "species": self.species,
        }


def environment_cluster(
    coords: Sequence[Sequence[float]],
    allowed_species: Sequence[Sequence[str]],
    roles: Sequence[str],
) -> Cluster:
    """A ``Cluster`` whose sites only match sites with the same allowed species and role."""
    return Cluster(
        species=["/".join(species) for species in allowed_species],
        coords=[list(map(float, xyz)) for xyz in coords],
        roles=list(roles),
    )


def environment_permutations(reference: Cluster, candidate: Cluster) -> list[tuple[int, ...]]:
    """Every distance-preserving assignment of ``candidate``'s sites to ``reference``'s.

    Entry ``i`` of each permutation is the candidate site that plays reference
    site ``i``. More than one permutation means the environment has a
    symmetry (rotation axis, mirror, ...); none means a different geometry.
    """
    if reference.signature != candidate.signature:
        return []
    return ClusterMatcher(reference, rtol=ENVIRONMENT_RTOL, atol=ENVIRONMENT_ATOL).permutations(candidate)


@dataclass(frozen=True)
class BarrierRule:
    """One validated ``RuleBarrierModel`` rule.

    Build rules from plain dictionaries with ``from_dict`` (the keys of model
    files and ``RuleBarrierModel(rules=[...])``); ``as_dict`` writes them
    back. Fields that do not apply to a rule's ``type`` are ``None``.

    ``count`` rules count the sites in ``sites`` (``"local"``: the event's
    local sites, ``"mobile"``: its two end sites, ``"all"``: both) carrying
    one of ``species``, and match when the count is ``count`` or within
    ``min_count``/``max_count``. ``exact`` rules match an event whose
    environment (end sites plus local sites) has the geometry and species of
    ``environment``, in any distance-preserving order.
    """

    name: str
    type: str
    properties: dict[str, float]
    species: tuple[str | int, ...] | None = None
    sites: str | None = None
    count: int | None = None
    min_count: int | None = None
    max_count: int | None = None
    environment: tuple[EnvironmentSite, ...] | None = None

    @classmethod
    def from_dict(cls, rule: dict[str, Any], default_name: str = "rule") -> "BarrierRule":
        """Validate a rule dictionary (count rules written before 0.5 are converted)."""
        if not isinstance(rule, dict):
            raise TypeError("Each barrier rule must be a dictionary")
        rule = cls._converted_legacy_rule(rule)
        rule_type = cls._parse_type(rule)
        fields: dict[str, Any] = {
            "name": str(rule.get("name") or default_name),
            "type": rule_type,
            "properties": cls._parse_properties(rule),
        }
        if rule_type == "count":
            fields["species"] = _species_list(rule.get("species"), "species")
            sites = rule.get("sites", "local")
            if sites not in SITE_SELECTORS:
                raise ValueError(
                    f"Unsupported sites selector {sites!r}. Supported selectors: {list(SITE_SELECTORS)}"
                )
            fields["sites"] = sites
            fields.update(cls._parse_count_constraints(rule))
        elif rule_type == "exact":
            environment = rule.get("environment")
            if not isinstance(environment, (list, tuple)) or not environment:
                raise ValueError("Exact rules need a non-empty 'environment' list")
            sites = tuple(
                site if isinstance(site, EnvironmentSite) else EnvironmentSite.from_dict(site)
                for site in environment
            )
            if sum(site.role == "mobile" for site in sites) != 2:
                raise ValueError("An exact rule's environment must have two 'mobile' sites (the hop ends)")
            fields["environment"] = sites
        return cls(**fields)

    def as_dict(self) -> dict[str, Any]:
        """The rule as a model-file dictionary."""
        payload: dict[str, Any] = {"name": self.name, "type": self.type, "properties": dict(self.properties)}
        if self.species is not None:
            payload["species"] = self.species[0] if len(self.species) == 1 else list(self.species)
        if self.sites is not None:
            payload["sites"] = self.sites
        for key in COUNT_KEYS:
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        if self.environment is not None:
            payload["environment"] = [site.as_dict() for site in self.environment]
        return payload

    def cluster(self) -> Cluster:
        """The environment of an exact rule as a ``Cluster``."""
        return environment_cluster(
            [site.coords for site in self.environment],
            [site.allowed_species for site in self.environment],
            [site.role for site in self.environment],
        )

    def count_matches(self, count: int) -> bool:
        if self.count is not None and count != self.count:
            return False
        if self.min_count is not None and count < self.min_count:
            return False
        if self.max_count is not None and count > self.max_count:
            return False
        return True

    @staticmethod
    def _converted_legacy_rule(rule: dict[str, Any]) -> dict[str, Any]:
        """A rule from before 0.5 in the current form, or an error explaining why it can't be."""
        rule_type = rule.get("type")
        name = rule.get("name", "?")
        if rule_type == "pattern" or "pattern" in rule:
            raise ValueError(
                f"Rule {name!r}: pattern rules were removed in 0.5. A pattern names "
                "the k-th local site, but an environment with a symmetry axis or a "
                "mirror has several equally valid site orders. Use a count rule or "
                "exact rules (RuleBarrierModel.entry_from_event_state)."
            )
        if "occupations" in rule or "mobile_ion_indices" in rule or "mobile_site_indices" in rule:
            raise ValueError(
                f"Rule {name!r}: rules keyed by absolute site indices (exact entries and "
                "event filters from before 0.5) are not converted. Exact rules now store "
                "the local environment; regenerate them with "
                "RuleBarrierModel.entry_from_event_state."
            )
        if rule_type not in ("state_count", "species_count") and not (
            rule_type is None and ("state" in rule or "occupation" in rule)
        ):
            return rule
        converted = {key: value for key, value in rule.items() if key not in ("state", "occupation")}
        converted["type"] = "count"
        if rule_type != "species_count" and "species" not in rule:
            state = rule.get("occupation", rule.get("state"))
            if isinstance(state, str):
                token = state.strip().lower()
                state = _LEGACY_STATE_ALIASES.get(token, int(token) if token.isdigit() else state)
            converted["species"] = state
        sites = rule.get("sites", "local_env")
        if not isinstance(sites, str) or sites not in _LEGACY_SITE_SELECTORS:
            raise ValueError(
                f"Rule {name!r}: the sites selector {sites!r} from before 0.5 has no "
                "equivalent; count rules use 'local', 'mobile' or 'all' (the event's sites)."
            )
        converted["sites"] = _LEGACY_SITE_SELECTORS[sites]
        return converted

    @staticmethod
    def _parse_type(rule: dict[str, Any]) -> str:
        rule_type = rule.get("type")
        if rule_type is None:
            if "environment" in rule:
                return "exact"
            if "species" in rule:
                return "count"
            return "constant"
        if not isinstance(rule_type, str) or rule_type.strip() not in RULE_TYPES:
            raise ValueError(f"Unsupported barrier rule type {rule_type!r}. Supported types: {list(RULE_TYPES)}")
        return rule_type.strip()

    @staticmethod
    def _parse_properties(rule: dict[str, Any]) -> dict[str, float]:
        properties = dict(rule.get("properties", {}))
        if "barrier" in rule:
            barrier = rule["barrier"]
            if isinstance(barrier, bool) or not isinstance(barrier, (int, float)):
                raise TypeError("'barrier' must be numeric")
            properties.setdefault("barrier", float(barrier))
        return _normalize_properties(properties)

    @staticmethod
    def _parse_count_constraints(rule: dict[str, Any]) -> dict[str, int]:
        constraints: dict[str, int] = {}
        for key in COUNT_KEYS:
            if key not in rule:
                continue
            value = rule[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"'{key}' must be an integer")
            if value < 0:
                raise ValueError(f"'{key}' must be non-negative")
            constraints[key] = int(value)
        if not constraints:
            raise ValueError("Count rules need 'count', 'min_count' or 'max_count'")
        if "count" in constraints and ("min_count" in constraints or "max_count" in constraints):
            raise ValueError("'count' cannot be combined with min_count or max_count")
        return constraints


@dataclass
class _ExactTable:
    """Consecutive exact rules, grouped by environment geometry for lookup.

    ``references[k]`` is the first environment of geometry ``k``; ``rules``
    maps ``(k, key)`` to a rule, where ``key`` is the smallest occupation
    tuple over all orders of the environment that match the reference.
    """

    references: list[Cluster]
    rules: dict[tuple[int, tuple[int, ...]], BarrierRule]

    @classmethod
    def from_rules(cls, rules: Sequence[BarrierRule]) -> "_ExactTable":
        table = cls([], {})
        for rule in rules:
            cluster = rule.cluster()
            states = [site.state_index for site in rule.environment]
            for geometry, reference in enumerate(table.references):
                permutations = environment_permutations(reference, cluster)
                if permutations:
                    break
            else:
                geometry = len(table.references)
                table.references.append(cluster)
                permutations = environment_permutations(cluster, cluster)
            key = min(tuple(states[index] for index in order) for order in permutations)
            if (geometry, key) in table.rules:
                raise ValueError(
                    f"Exact rule {rule.name!r} has the same environment as "
                    f"{table.rules[(geometry, key)].name!r} (up to symmetry)"
                )
            table.rules[(geometry, key)] = rule
        return table


class RuleBarrierModel(BarrierModel):
    """Barriers from ordered rules (see the module docstring).

    Parameters:
        rules: Rule dictionaries or ``BarrierRule`` objects, in order; the
            first matching rule is used.
        name: Model name.
        default_properties: Properties used when no rule matches.
        default_barrier: Shortcut for ``default_properties={"barrier": value}``.
        default_property: Property ``rule_value`` returns by default.
        probability_mode: Only ``"barrier_arrhenius"``.
        probability_property: Property used as the barrier (meV) in
            ``compute_barriers``.

    Rule types:
        ``constant``
            Always matches. ``default_barrier`` is usually clearer.
        ``count``
            The number of sites carrying one of ``species`` among the event's
            ``"local"`` sites (default), its two ``"mobile"`` end sites, or
            ``"all"`` of them, compared with ``count`` or
            ``min_count``/``max_count``. Species are names (``"Na"``,
            ``"X"`` for a vacancy) looked up through each site's allowed
            species, or species indices (an integer matches the site state
            with that index on every site).
        ``exact``
            A tabulated environment: the two end sites and the local sites
            with positions and species. An event matches if its own
            environment has the same geometry and species in any
            distance-preserving order, so one entry covers all
            symmetry-equivalent events and orientations. Make entries with
            ``entry_from_event_state``.

    Examples:
        Constant barrier::

            model = RuleBarrierModel.constant_barrier(300.0)

        At least three Na on the local sites::

            model = RuleBarrierModel(default_barrier=300.0)
            model.add_count_rule(name="crowded", species="Na", min_count=3, barrier=450.0)

        A tabulated environment::

            entry = RuleBarrierModel.entry_from_event_state(event, state, {"barrier": 250.0})
            model = RuleBarrierModel.from_exact_entries([entry], default_barrier=300.0)
    """

    MODEL_TYPE = "rule_barrier"
    LEGACY_MODEL_TYPES = ("local_barrier",)
    PAYLOAD_KEY = "rule_barrier"
    SUPPORTED_PROBABILITY_MODE = "barrier_arrhenius"

    def __init__(
        self,
        rules: Optional[list[dict[str, Any] | BarrierRule]] = None,
        name: str = "RuleBarrierModel",
        default_properties: Optional[dict[str, float]] = None,
        default_barrier: Optional[float] = None,
        default_property: str = "barrier",
        probability_mode: str = SUPPORTED_PROBABILITY_MODE,
        probability_property: str = "barrier",
    ) -> None:
        super().__init__(name=name)
        self.name = name
        self.default_property = default_property
        self.probability_mode = probability_mode
        self.probability_property = probability_property
        self.default_properties = (
            _normalize_properties(default_properties) if default_properties is not None else None
        )
        if default_barrier is not None:
            if isinstance(default_barrier, bool) or not isinstance(default_barrier, (int, float)):
                raise TypeError("'default_barrier' must be numeric")
            if self.default_properties is None:
                self.default_properties = {}
            self.default_properties.setdefault("barrier", float(default_barrier))
        self.rules: list[BarrierRule] = []
        self.build(rules=rules or [])

    @classmethod
    def constant_barrier(cls, barrier: float, name: str = "ConstantBarrierModel", **kwargs) -> "RuleBarrierModel":
        """A model with no rules that gives ``barrier`` (meV) for every event."""
        return cls(name=name, default_barrier=barrier, **kwargs)

    @classmethod
    def entry_from_event_state(
        cls,
        event: Event,
        state: SimulationState,
        properties: dict[str, float],
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        """An exact rule for ``event``'s environment as it is in ``state``.

        The environment is the event's two end sites and its local sites:
        their positions relative to the first end site (nearest periodic
        images), allowed species and current species. The rule matches every
        event with an equivalent environment (see the class docstring).
        """
        sites = _environment_sites(event)
        coords, allowed, roles = _environment_geometry(event, state.lattice_structure)
        occupations = state.occupations
        entry = {
            "type": "exact",
            "properties": dict(properties),
            "environment": [
                EnvironmentSite(
                    coords=tuple(float(value) for value in xyz),
                    allowed_species=species,
                    role=role,
                    species=species[int(occupations[site])],
                ).as_dict()
                for site, xyz, species, role in zip(sites, coords, allowed, roles)
            ],
        }
        if name is not None:
            entry["name"] = name
        return entry

    @classmethod
    def from_exact_entries(cls, entries: list[dict[str, Any] | BarrierRule], **kwargs) -> "RuleBarrierModel":
        """A model from exact entries (``entry_from_event_state``); ``kwargs`` as for the constructor.

        Entries with the same environment up to symmetry are rejected.
        """
        rules: list[dict[str, Any]] = []
        for index, entry in enumerate(entries):
            payload = entry.as_dict() if hasattr(entry, "as_dict") else dict(entry)
            payload["type"] = "exact"
            payload.setdefault("name", f"exact_{index}")
            rules.append(payload)
        return cls(rules=rules, **kwargs)

    def _validate_probability_mode(self) -> None:
        if self.probability_mode != self.SUPPORTED_PROBABILITY_MODE:
            raise ValueError(f"Unsupported probability mode '{self.probability_mode}' for RuleBarrierModel")

    def add_rule(self, rule: dict[str, Any] | BarrierRule) -> str:
        """Add one rule at the end of the rule list; return its name."""
        if not isinstance(rule, BarrierRule):
            rule = BarrierRule.from_dict(rule, default_name=f"rule_{len(self.rules)}")
        self.rules.append(rule)
        try:
            self._compile()
        except ValueError:
            self.rules.pop()
            self._compile()
            raise
        return rule.name

    def add_count_rule(
        self,
        species: str | int | Sequence[str | int],
        barrier: Optional[float] = None,
        properties: Optional[dict[str, float]] = None,
        name: Optional[str] = None,
        sites: str = "local",
        count: Optional[int] = None,
        min_count: Optional[int] = None,
        max_count: Optional[int] = None,
    ) -> str:
        """Add a rule on how many of the event's ``sites`` carry one of ``species``; return its name.

        ``sites`` is ``"local"``, ``"mobile"`` or ``"all"``. Give ``count``
        or a ``min_count``/``max_count`` range.
        """
        rule: dict[str, Any] = {"type": "count", "species": species, "sites": sites, "properties": dict(properties or {})}
        for key, value in (("count", count), ("min_count", min_count), ("max_count", max_count), ("barrier", barrier), ("name", name)):
            if value is not None:
                rule[key] = value
        return self.add_rule(rule)

    def build(
        self,
        rules: Optional[list[dict[str, Any] | BarrierRule]] = None,
        default_properties: Optional[dict[str, float]] = None,
        default_barrier: Optional[float] = None,
        default_property: Optional[str] = None,
        probability_mode: Optional[str] = None,
        probability_property: Optional[str] = None,
    ) -> None:
        """Replace this model's rules (and the given options)."""
        if default_properties is not None:
            self.default_properties = _normalize_properties(default_properties)
        if default_barrier is not None:
            if self.default_properties is None:
                self.default_properties = {}
            self.default_properties.setdefault("barrier", float(default_barrier))
        if default_property is not None:
            self.default_property = default_property
        if probability_mode is not None:
            self.probability_mode = probability_mode
        if probability_property is not None:
            self.probability_property = probability_property
        self._validate_probability_mode()
        if not isinstance(rules if rules is not None else [], list):
            raise TypeError("'rules' must be a list")
        self.rules = [
            rule if isinstance(rule, BarrierRule) else BarrierRule.from_dict(rule, default_name=f"rule_{index}")
            for index, rule in enumerate(rules or [])
        ]
        self._compile()

    def _compile(self) -> None:
        """Group consecutive exact rules into lookup tables; reset per-event caches."""
        plan: list[BarrierRule | _ExactTable] = []
        exact: list[BarrierRule] = []
        for rule in self.rules:
            if rule.type == "exact":
                exact.append(rule)
                continue
            if exact:
                plan.append(_ExactTable.from_rules(exact))
                exact = []
            plan.append(rule)
        if exact:
            plan.append(_ExactTable.from_rules(exact))
        self._plan = plan
        self._event_cache: dict[int, tuple] = {}
        self._geometry_cache: dict[tuple, list] = {}
        self._species_tables: dict[int, Any] = {}

    @property
    def uses_local_sites(self) -> bool:
        """Whether any rule reads local sites (exact rules, count rules over ``"local"``/``"all"``).

        Constant rules and count rules over ``"mobile"`` sites read only the
        end sites. Subclasses may compute barriers differently, so they keep
        the local sites (see ``Model.uses_local_sites``).
        """
        if type(self) is not RuleBarrierModel:
            return True
        for item in self._plan:
            if isinstance(item, _ExactTable) or (item.type == "count" and item.sites != "mobile"):
                return True
            if item.type == "constant":
                return False  # later rules are never reached
        return False

    def initialize_state(self, *, state, event_library=None, settings=None) -> None:
        """Prepare the rates of ``event_library``.

        Without exact rules the rules become arrays for a compiled kernel
        (``RuleBatchRates``). With exact rules every event's environment is
        matched against them once, before the run; events with the same
        geometry (for example, lattice translations of each other) share
        one match.
        """
        self._event_cache = {}
        self._geometry_cache = {}
        self._species_tables = {}
        self._batch_rates = None
        if event_library is None:
            return
        if type(self) is RuleBarrierModel and isinstance(event_library, EventLibrary):
            self._batch_rates = RuleBatchRates.build(
                self, event_library=event_library, lattice_structure=state.lattice_structure
            )
        if any(isinstance(item, _ExactTable) for item in self._plan):
            for event in event_library.events:
                self._event_data(event, state.lattice_structure)

    def compute_rates(self, *, events, event_indices, settings, state) -> np.ndarray:
        """Rates in Hz (see ``BarrierModel.compute_rates``), compiled when ``initialize_state`` could."""
        batch = getattr(self, "_batch_rates", None)
        if batch is not None and batch.can_evaluate(self, events, state):
            return batch.compute(event_indices=event_indices, settings=settings, state=state)
        return super().compute_rates(events=events, event_indices=event_indices, settings=settings, state=state)

    def compiled_rates(self, *, events, settings, state) -> CompiledRates | None:
        """The compiled rate kernel, when ``compute_rates`` uses it (see ``RateModel``)."""
        batch = getattr(self, "_batch_rates", None)
        if batch is None or type(self) is not RuleBarrierModel or not batch.can_evaluate(self, events, state):
            return None
        return batch.compiled_rates(settings, state)

    def _event_data(self, event: Event, lattice_structure) -> tuple:
        """Site groups of ``event`` and, per exact table, its geometry and site orders (cached).

        The entry is reused only while the event keeps the same index tuples.
        """
        mobile = event.mobile_site_indices
        local = event.local_site_indices
        cached = self._event_cache.get(id(event))
        if cached is not None and cached[0] is event and cached[1] is mobile and cached[2] is local:
            return cached[3]
        mobile_sites = tuple(int(site) for site in mobile)
        local_sites = tuple(int(site) for site in local)
        groups = {
            "mobile": mobile_sites,
            "local": local_sites,
            "all": tuple(dict.fromkeys(mobile_sites + local_sites)),
        }
        exact = []
        tables = [item for item in self._plan if isinstance(item, _ExactTable)]
        if tables:
            sites = groups["all"]
            coords, allowed, roles = _environment_geometry(event, lattice_structure)
            # Per table: the matching geometry and the orders of the environment's positions.
            key = (np.round(coords, 6).tobytes(), tuple(allowed), tuple(roles))
            matches = self._geometry_cache.get(key)
            if matches is None:
                cluster = environment_cluster(coords, allowed, roles)
                matches = []
                for table in tables:
                    match = None
                    for geometry, reference in enumerate(table.references):
                        permutations = environment_permutations(reference, cluster)
                        if permutations:
                            match = (geometry, permutations)
                            break
                    matches.append(match)
                self._geometry_cache[key] = matches
            for match in matches:
                if match is None:
                    exact.append(None)
                    continue
                geometry, permutations = match
                exact.append((geometry, [tuple(sites[index] for index in order) for order in permutations]))
        data = (groups, exact)
        self._event_cache[id(event)] = (event, mobile, local, data)
        return data

    def _species_table(self, rule: BarrierRule, lattice_structure) -> tuple[tuple[int, ...], list[frozenset]]:
        """For a count rule: each active site's unit-cell site, and per unit-cell site the matching states."""
        site_order = lattice_structure.active_site_order
        key = (id(rule), id(site_order))
        table = self._species_tables.get(key)
        if table is None:
            matching = []
            for allowed in site_order.allowed_species_by_primitive_site:
                states = set()
                for state_index, species in enumerate(allowed):
                    for wanted in rule.species:
                        if wanted == state_index if isinstance(wanted, int) else _same_species(wanted, species):
                            states.add(state_index)
                matching.append(frozenset(states))
            table = (tuple(site_order.active_to_primitive), matching)
            self._species_tables[key] = table
        return table

    def _matched_properties(self, state: SimulationState, event: Event) -> dict[str, float]:
        if state is None:
            raise ValueError("state is required")
        if event is None:
            raise ValueError("event is required")
        lattice_structure = state.lattice_structure
        groups, exact = self._event_data(event, lattice_structure)
        occupations = state.occupations
        table_index = 0
        for item in self._plan:
            if isinstance(item, _ExactTable):
                match = exact[table_index]
                table_index += 1
                if match is None:
                    continue
                geometry, orders = match
                key = min(tuple(occupations[site] for site in order) for order in orders)
                rule = item.rules.get((geometry, key))
                if rule is not None:
                    return rule.properties
            elif item.type == "constant":
                return item.properties
            else:
                primitive, matching = self._species_table(item, lattice_structure)
                count = sum(1 for site in groups[item.sites] if occupations[site] in matching[primitive[site]])
                if item.count_matches(count):
                    return item.properties

        if self.default_properties is not None:
            return self.default_properties
        raise KeyError(
            "No barrier rule matched and no default_properties were provided: "
            f"mobile_site_indices={tuple(event.mobile_site_indices)}, "
            f"local_site_indices={tuple(event.local_site_indices)}, "
            f"occupations={tuple(occupations[site] for site in groups['all'])}"
        )

    def rule_value(
        self,
        *,
        event: Event,
        state: SimulationState,
        property_name: Optional[str] = None,
    ) -> float:
        """The value of ``property_name`` (default ``default_property``) of the first matching rule."""
        properties = self._matched_properties(state=state, event=event)
        selected_property = property_name or self.default_property
        if selected_property not in properties:
            raise KeyError(
                f"Property '{selected_property}' not found in matched local barrier rule"
            )
        return float(properties[selected_property])

    def compute_barriers(self, *, events, event_indices, settings, state) -> np.ndarray:
        """Barriers in meV (the ``probability_property`` of the matching rules)."""
        self._validate_probability_mode()
        return np.array(
            [
                self.rule_value(event=events[index], state=state, property_name=self.probability_property)
                for index in event_indices
            ],
            dtype=np.float64,
        )

    def __str__(self) -> str:
        return (
            f"RuleBarrierModel(name={self.name}, rules={len(self.rules)}, "
            f"default_property={self.default_property}, "
            f"probability_property={self.probability_property})"
        )

    def __repr__(self) -> str:
        return (
            "RuleBarrierModel("
            f"name={self.name!r}, rules={len(self.rules)}, "
            f"default_property={self.default_property!r}, "
            f"probability_mode={self.probability_mode!r}, "
            f"probability_property={self.probability_property!r})"
        )

    def as_dict(self) -> dict[str, Any]:
        """Serialize model payload."""
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "name": self.name,
            "default_property": self.default_property,
            "probability_mode": self.probability_mode,
            "probability_property": self.probability_property,
            "default_properties": (
                dict(self.default_properties)
                if self.default_properties is not None
                else None
            ),
            "rules": [rule.as_dict() for rule in self.rules],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleBarrierModel":
        """Deserialize from in-memory payload."""
        if not isinstance(data, dict):
            raise ValueError("RuleBarrierModel payload must be a JSON object")
        data = cls._unwrap_model_file(data)
        if data.get("site_species"):
            logger.warning(
                "RuleBarrierModel: 'site_species' (before 0.5) is ignored; count rules "
                "look species up through each site's allowed species."
            )
        return cls(
            rules=data.get("rules", []),
            name=data.get("name", "RuleBarrierModel"),
            default_properties=data.get("default_properties"),
            default_barrier=data.get("default_barrier"),
            default_property=data.get("default_property", "barrier"),
            probability_mode=data.get(
                "probability_mode", cls.SUPPORTED_PROBABILITY_MODE
            ),
            probability_property=data.get("probability_property", "barrier"),
        )


def _environment_sites(event: Event) -> tuple[int, ...]:
    """The event's end sites, then its local sites (each once)."""
    return tuple(dict.fromkeys(int(site) for site in (*event.mobile_site_indices, *event.local_site_indices)))


def _environment_geometry(event: Event, lattice_structure) -> tuple[np.ndarray, list[tuple[str, ...]], list[str]]:
    """Positions (Angstrom, relative to the first end site), allowed species and roles of the event's sites."""
    sites = _environment_sites(event)
    site_order = lattice_structure.active_site_order
    if site_order is None:
        raise ValueError("Exact rules need a lattice structure with active sites")
    pairs = np.array([[sites[0], site] for site in sites], dtype=np.int64)
    coords = site_order.active_site_vectors(pairs)
    allowed_by_primitive = site_order.allowed_species_by_primitive_site
    allowed = [tuple(allowed_by_primitive[site_order.active_to_primitive[site]]) for site in sites]
    mobile = {int(site) for site in event.mobile_site_indices}
    roles = ["mobile" if site in mobile else "local" for site in sites]
    return coords, allowed, roles
