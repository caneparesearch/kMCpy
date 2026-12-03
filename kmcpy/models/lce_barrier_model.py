"""Barriers from local cluster expansions: ``E_a = E_KRA + Delta E / 2`` (``LCEBarrierModel``).

The model combines a KRA model with an optional energy-change model, and is
the entry of the LCE workflow (``build``, ``fit``, ``hop_events``,
``endpoint_pairs``).

Author: Zeyu Deng
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping, Optional, Sequence, TYPE_CHECKING
import numpy as np

from kmcpy.models.base import BarrierModel, CompiledRates, Model, PropertyModel, MODEL_FILETYPE, require_model_type
from kmcpy.models.registry import model_class_for_payload
from kmcpy.models.lce_batch_rates import LCEBatchRates
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.local_cluster_space import LocalClusterSpace, center_site_index, cluster_cutoff_list
from kmcpy.models.fitting.report import FitReport
from kmcpy.event import Event
from kmcpy.event.generators import hop_target_labels
from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
from kmcpy.structure.species import species_label
from kmcpy.structure.state import SimulationState

if TYPE_CHECKING:
    from kmcpy.simulator.settings import SimulationSettings

logger = logging.getLogger(__name__)

# Model parts fitted by LCEBarrierModel.fit and the NEBEntry value each is fitted to.
PART_TARGETS = {"kra": "e_kra", "delta_e": "delta_e"}
# Payload key of the energy-change part ("site" before 0.5).
DELTA_E_KEY = "delta_e"
# Alphas tried when fit() chooses alpha by leave-one-out cross-validation.



class LCEBarrierModel(BarrierModel):
    """Barriers ``E_KRA + Delta E / 2`` from a KRA model and an optional energy-change model.

    Both parts are ``PropertyModel`` objects evaluated with ``predict``. The
    ``kra_model`` is a ``LocalClusterExpansion`` and gives ``E_KRA``. The
    ``delta_e_model`` gives ``Delta E = E_after_hop - E_before_hop`` in meV,
    for the direction each event would happen from the current occupation
    (a ``LocalClusterExpansion`` with ``target="delta_e"``, or e.g. a
    ``ExternalDeltaEModel``). Rates follow from ``BarrierModel``.

    Example::

        model = LCEBarrierModel.build(lattice, site="Na1", cutoff=4.0)
        model.fit(entries)
        rates = model.compute_rates(events=events, event_indices=[0, 1], settings=settings, state=state)
    """

    MODEL_TYPE = "lce_barrier"
    LEGACY_MODEL_TYPES = ("composite_lce",)

    def __init__(
        self,
        *,
        kra_model: Optional[LocalClusterExpansion] = None,
        delta_e_model: Optional[PropertyModel] = None,
        kra_fit_metadata: Optional[dict[str, Any]] = None,
        delta_e_fit_metadata: Optional[dict[str, Any]] = None,
        **kwargs,
    ):
        """
        Args:
            kra_model: ``LocalClusterExpansion`` for E_KRA (``target="kra"``).
            delta_e_model: ``PropertyModel`` for the energy change of a hop,
                ``E_after_hop - E_before_hop`` in meV for the direction the
                event would happen; ``None`` for no energy change. A
                ``LocalClusterExpansion`` must have ``target="delta_e"``.
        """
        if kra_model is not None and not isinstance(kra_model, LocalClusterExpansion):
            raise TypeError(f"KRA model must be a LocalClusterExpansion instance, got {type(kra_model)}")
        if delta_e_model is not None and not isinstance(delta_e_model, PropertyModel):
            raise TypeError(
                f"delta_e_model must be a PropertyModel (with predict(...)), got {type(delta_e_model)}"
            )
        for part, model in (("kra", kra_model), ("delta_e", delta_e_model)):
            target = getattr(model, "target", part) if isinstance(model, LocalClusterExpansion) else part
            if target != part:
                raise ValueError(
                    f"The {part} LocalClusterExpansion has target={target!r}; it must be {part!r}, "
                    f"which sets how its value depends on the hop direction. Set "
                    f"model.target = {part!r} if it was fitted to {PART_TARGETS[part]}."
                )

        models = []
        if delta_e_model:
            models.append(delta_e_model)
        if kra_model:
            models.append(kra_model)

        super().__init__(**kwargs)

        self.models = models
        self.delta_e_model = delta_e_model
        self.kra_model = kra_model
        self.kra_fit_metadata = kra_fit_metadata or {"time_stamp": None, "time": None}
        self.delta_e_fit_metadata = delta_e_fit_metadata or {"time_stamp": None, "time": None}
        # NEB entries and report of the last fit(); saved with the model.
        self.entries: list = []
        self.fit_report: FitReport | None = None
        # Hops and local environment set by build(): {"site": label, "cutoff": Angstrom}.
        self.environment: dict[str, Any] | None = None

    def __str__(self) -> str:
        lines = [f"LCEBarrierModel ({len(self.entries)} NEB entries)"]
        if self.environment is not None:
            env = self.environment
            if "hop" in env:
                lines.append(f"  {'-'.join(env['hop'])} hops, local environment {env['cutoff']} Angstrom around either end")
            else:
                lines.append(f"  hops from {env['site']}, local environment {env['cutoff']} Angstrom around it")
        for part, model in (("kra", self.kra_model), ("delta_e", self.delta_e_model)):
            if isinstance(model, LocalClusterExpansion) and model.cluster_space is not None:
                state = "fitted" if model.has_parameters() else "not fitted"
                space = model.cluster_space
                lines.append(f"  {part}: {space.n_sites} local sites, {space.n_functions} cluster functions, {state}")
            elif model is not None:
                lines.append(f"  {part}: {type(model).__name__}")
        if self.fit_report is not None:
            lines.append(str(self.fit_report))
        return "\n".join(lines)

    @classmethod
    def build(
        cls,
        lattice_structure,
        site=None,
        hop=None,
        cutoff: float = 4.0,
        cluster_cutoffs: Mapping | None = None,
        delta_e: bool = True,
        local_site_order=None,
    ) -> "LCEBarrierModel":
        """Set up an unfitted model: the hops, their local environment, and its clusters.

        Args:
            lattice_structure: The ``LatticeStructure`` (unit cell) of the study.
            site: Hops start from this site, e.g. ``"Na1"`` (a CIF label), and
                the local environment is centered on it. Default: the first
                site that can hold a vacancy.
            hop: ``(start, end)`` labels, e.g. ``("Na1", "Na2")``, to center
                the environment on each hop instead: the sites within
                ``cutoff`` of either end, with clusters grouped by the
                symmetry of the hop. For a hop between identical sites
                (``("Li1", "Li1")``), the KRA part is fitted symmetric and the
                site part antisymmetric under reversing the hop.
            cutoff: Radius of the local environment (Angstrom).
            cluster_cutoffs: Largest cluster size per cluster type (Angstrom),
                e.g. ``{2: 6.0, 3: 6.0}`` for pairs and triplets up to 6
                Angstrom and no quadruplets (the default). Use
                ``{"kra": {...}, "delta_e": {...}}`` to give the two parts
                different clusters.
            delta_e: Also build an energy-change part (fitted to ``delta_e``).
            local_site_order: Ordering of the local sites. The default is
                the order the event generator uses, so the model lines up
                with events from ``kmcpy.HopEvents``.

        Fit it with ``fit``. The model records its hops and local
        environment, so a simulation can generate matching events from it
        (``hop_events``).
        """
        if hop is not None and site is not None:
            raise ValueError("Give one of site= or hop=")
        center = {"hop": tuple(hop)} if hop is not None else {"site": center_site_index(lattice_structure, site)}
        # One cluster space per distinct set of cluster sizes; parts with the
        # same sizes share it.
        spaces = {}
        parts = {}
        for part in ("kra", "delta_e") if delta_e else ("kra",):
            sizes = tuple(cluster_cutoff_list(_per_part(cluster_cutoffs, part)))
            if sizes not in spaces:
                spaces[sizes] = LocalClusterSpace.build(
                    lattice_structure,
                    **center,
                    cutoff=cutoff,
                    cluster_cutoffs=dict(zip((2, 3, 4), sizes)),
                    local_site_order=local_site_order,
                )
            parts[part] = LocalClusterExpansion(spaces[sizes], target=part)
        composite = cls(kra_model=parts["kra"], delta_e_model=parts.get("delta_e"))
        if hop is not None:
            composite.environment = {"hop": list(hop), "cutoff": float(cutoff)}
        else:
            composite.environment = {
                "site": lattice_structure.template_structure[center["site"]].properties.get("label"),
                "cutoff": float(cutoff),
            }
        return composite

    def hop_events(self):
        """``kmcpy.HopEvents`` with this model's hop and local environment.

        ``None`` for models without a recorded environment (assembled from
        parts or built with an older kMCpy); pass events to the simulation
        yourself then.
        """
        if self.environment is None:
            return None
        from kmcpy.event import HopEvents

        env = self.environment
        if "hop" in env:
            return HopEvents(cutoff=env["cutoff"], hop=tuple(env["hop"]))
        return HopEvents(cutoff=env["cutoff"], site=env["site"])

    def endpoint_pairs(self, lattice_structure, unique: bool = False, **enumerate_options):
        """NEB endpoint pairs for this model's hop, in ``lattice_structure``.

        ``lattice_structure`` is the lattice of the model or a supercell of it
        (``make_supercell``). The hop runs from the first site labelled like
        the model's site (or hop start) to its nearest neighbor it can hop
        to. The varied sites are the environment's sites that can hold more
        than one species, without the two hop sites (each pair sets those):
        for a site-centered model the sites within the cutoff of the start
        site, for a hop-centered model those within the cutoff of either end
        (the cell must then hold the hop environment without repeating a
        site). ``species_counts`` therefore counts the environment only.
        ``enumerate_options`` go to ``LocalStructureEnumerator.enumerate``,
        e.g. ``variable_species=["Si", "P"]``, ``species_counts=...``,
        ``max_results=20``. With ``unique=True`` pairs that are the same NEB
        calculation by symmetry are merged into one, whose
        ``metadata["equivalent_pairs"]`` counts them.
        """
        from kmcpy.structure.local_structure_enumerator import LocalStructureEnumerator

        if self.environment is None:
            raise ValueError("This model does not record its hop; build it with LCEBarrierModel.build(...)")
        env = self.environment
        enumerator = LocalStructureEnumerator(lattice_structure)
        if "hop" in env:
            start_label, end_label = env["hop"]
            hop = _hop_active_sites(lattice_structure, start_label, [end_label])
            local = LocalLatticeStructure.from_hop(lattice_structure, (start_label, end_label), env["cutoff"])
            sites = local.sites_of(lattice_structure, *hop)
            # The sphere around the start site holds every site near either end.
            radius = env["cutoff"] + float(np.linalg.norm(local.hop_vector))
        else:
            targets = hop_target_labels(lattice_structure, env["site"], env["cutoff"])
            hop = _hop_active_sites(lattice_structure, env["site"], targets)
            radius = env["cutoff"]
            sites = [
                site
                for site in enumerator.local_site_indices(
                    hop[0],
                    radius,
                    enumerate_options.get("local_site_order"),
                    enumerate_options.get("exclude_center_site"),
                )
                if site not in hop
            ]
        if "variable_site_indices" not in enumerate_options:
            wanted = enumerate_options.get("variable_species")
            wanted = None if wanted is None else {species_label(species) for species in wanted}
            allowed = enumerator.active_lattice_structure.allowed_species
            enumerate_options["variable_site_indices"] = [
                site for site in sites
                if allowed[site] and len(allowed[site]) > 1
                and (wanted is None or {species_label(species) for species in allowed[site]} & wanted)
            ]
        return enumerator.endpoint_pairs(hop, cutoff=radius, unique=unique, **enumerate_options)

    def fit(
        self,
        entries: Sequence,
        alpha: float | Mapping[str, float] | None = None,
        weights: Mapping | Callable | None = None,
        exclude: Sequence[str] = (),
    ) -> FitReport:
        """Fit the model to NEB entries and return a ``FitReport``.

        The KRA part is fitted to ``entry.e_kra`` and the site part to
        ``entry.delta_e`` (in the model's hop direction). Every choice is an
        argument; call ``fit`` again with other values to refit.

        Args:
            entries: ``NEBEntry`` objects; each must be the model's kind of hop.
            alpha: Lasso regularization. ``None`` chooses it by leave-one-out
                cross-validation; a number is used for both parts;
                ``{"kra": ..., "delta_e": ...}`` sets each part.
            weights: Per-entry weights (default 1): ``{entry name: weight}``
                (unlisted entries keep 1), a function ``entry -> weight``, or
                ``{"kra": ..., "delta_e": ...}`` with one of those per part.
            exclude: Names of entries to leave out of this fit.
        """
        entries = list(entries)
        names = [entry.name or f"#{index}" for index, entry in enumerate(entries)]
        if len(set(names)) != len(names):
            raise ValueError("NEB entries need unique names to be fitted")
        unknown = sorted(set(exclude) - set(names))
        if unknown:
            raise ValueError(f"exclude names unknown entries: {unknown}")
        used = [(name, entry) for name, entry in zip(names, entries) if name not in set(exclude)]
        if len(used) < 3:
            raise ValueError(f"fit needs at least 3 NEB entries, got {len(used)}")

        used_names = {name for name, _ in used}
        parts = {"kra": self.kra_model}
        if isinstance(self.delta_e_model, LocalClusterExpansion):
            parts["delta_e"] = self.delta_e_model
        results = {}
        for part, model in parts.items():
            part_weights = _per_part(weights, part)
            if isinstance(part_weights, Mapping):
                unknown = sorted(set(part_weights) - set(names))
                if unknown:
                    raise ValueError(f"weights name unknown entries: {unknown}")
                part_weights = {name: value for name, value in part_weights.items() if name in used_names}
            results[part] = model.fit(
                [entry for _, entry in used],
                alpha=_per_part(alpha, part),
                weights=part_weights,
                names=[name for name, _ in used],
            )

        self.entries = entries
        self.fit_report = FitReport(parts=results, excluded=sorted(set(exclude)))
        now = datetime.now()
        for part, result in results.items():
            metadata = {
                "time_stamp": now.timestamp(),
                "time": now.strftime("%m/%d/%Y, %H:%M:%S"),
                "alpha": result.alpha,
                "rmse": result.rmse,
                "loocv": result.loocv,
                "n_entries": len(result.names),
            }
            setattr(self, f"{part}_fit_metadata", metadata)
        return self.fit_report

    def extra_sites(self, event_library):
        """The sites the KRA and energy-change parts use (see ``Model.extra_sites``)."""
        extra = [
            sites
            for model in (self.kra_model, self.delta_e_model)
            if model is not None
            for sites in [model.extra_sites(event_library)]
            if sites is not None
        ]
        if not extra:
            return None
        return [
            sorted({*event.mobile_site_indices, *event.local_site_indices, *(site for sites in extra for site in sites[index])})
            for index, event in enumerate(event_library.events)
        ]

    def initialize_state(self, *, state: SimulationState, event_library=None, settings=None) -> None:
        """Initialize both parts, and the batched rates when both are plain LCEs."""
        for model in (self.kra_model, self.delta_e_model):
            if model is not None:
                model.initialize_state(state=state, event_library=event_library, settings=settings)
        self._batch_rates = LCEBatchRates.build(self, event_library=event_library, state=state)

    def apply_event(self, *, event: Event, state: SimulationState) -> None:
        """Commit an accepted event to both parts and the batched rates."""
        for model in (self.kra_model, self.delta_e_model):
            if model is not None:
                model.apply_event(event=event, state=state)
        batch = getattr(self, "_batch_rates", None)
        if batch is not None:
            batch.apply_event(event, state)

    def compute_barriers(self, *, events, event_indices, settings, state: SimulationState) -> np.ndarray:
        """Barriers ``E_KRA + Delta E / 2`` in meV of events that can happen from ``state``."""
        event_indices = np.asarray(event_indices, dtype=np.int64)
        barriers = np.asarray(
            self.kra_model.predict(events=events, event_indices=event_indices, state=state), dtype=np.float64
        )
        if self.delta_e_model is not None:
            delta_e = np.asarray(
                self.delta_e_model.predict(events=events, event_indices=event_indices, state=state), dtype=np.float64
            )
            barriers = barriers + delta_e / 2
        return barriers

    def compute_rates(self, *, events, event_indices, settings: "SimulationSettings", state: SimulationState) -> np.ndarray:
        """Rates in Hz (see ``RateModel.compute_rates``).

        When both parts are plain ``LocalClusterExpansion`` objects and
        ``initialize_state`` received the event library, all rates are
        evaluated in one compiled call, which gives the same values as the
        Arrhenius step on ``compute_barriers``.
        """
        batch = getattr(self, "_batch_rates", None)
        if batch is not None and batch.can_evaluate(self, events, state):
            return batch.compute(event_indices=event_indices, settings=settings, state=state)
        return super().compute_rates(events=events, event_indices=event_indices, settings=settings, state=state)

    def compiled_rates(self, *, events, settings, state) -> CompiledRates | None:
        """The batched rate kernel, when ``compute_rates`` uses it (see ``RateModel``)."""
        batch = getattr(self, "_batch_rates", None)
        if (
            batch is None
            or not batch.can_evaluate(self, events, state)
            or type(self).compute_rates is not LCEBarrierModel.compute_rates
            or type(self).apply_event is not LCEBarrierModel.apply_event
            or any(
                type(model).apply_event is not Model.apply_event
                for model in (self.kra_model, self.delta_e_model)
                if model is not None
            )
        ):
            return None
        return batch.compiled_rates(settings, state)

    def __repr__(self):
        return f"LCEBarrierModel(delta_e_model={self.delta_e_model}, kra_model={self.kra_model})"

    def as_dict(self):
        """Serialize this model to the standard model-file payload."""
        if self.kra_model is None:
            raise ValueError("Cannot serialize LCEBarrierModel: kra_model is missing")

        data = {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "filetype": MODEL_FILETYPE,
            "model_type": self.MODEL_TYPE,
            "kra": PartPayload.from_model(self.kra_model, self.kra_fit_metadata, "kra").as_dict(),
        }
        if self.delta_e_model is not None:
            data["delta_e"] = PartPayload.from_model(self.delta_e_model, self.delta_e_fit_metadata, "delta_e").as_dict()
        if self.environment is not None:
            data["environment"] = dict(self.environment)
        if self.entries:
            data["entries"] = [entry.as_dict() for entry in self.entries]
        if self.fit_report is not None:
            data["fit_report"] = self.fit_report.as_dict()

        self._validate_dict(data)
        return data

    @classmethod
    def _validate_dict(cls, data: dict[str, Any]) -> None:
        """Validate a serialized LCEBarrierModel payload."""
        payload = require_model_type(data, cls.MODEL_TYPE, cls.LEGACY_MODEL_TYPES)
        if "kra" not in payload:
            raise ValueError("LCEBarrierModel payload must contain required key 'kra'")

        PartPayload.from_dict(payload["kra"], "kra", lce_only=True)
        delta_e_data = payload.get(DELTA_E_KEY, payload.get("site"))  # "site" before 0.5
        if delta_e_data is not None:
            PartPayload.from_dict(delta_e_data, "delta_e")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LCEBarrierModel":
        """Create a LCEBarrierModel from a serialized payload."""
        cls._validate_dict(data)

        kra = PartPayload.from_dict(data["kra"], "kra", lce_only=True)
        delta_e_data = data.get(DELTA_E_KEY, data.get("site"))  # "site" before 0.5
        delta_e = None if delta_e_data is None else PartPayload.from_dict(delta_e_data, "delta_e")
        kra_model = kra.to_model()
        delta_e_model = None if delta_e is None else delta_e.to_model()
        delta_e_fit_metadata = None if delta_e is None else delta_e.fit_metadata

        model = cls(
            delta_e_model=delta_e_model,
            kra_model=kra_model,
            kra_fit_metadata=kra.fit_metadata,
            delta_e_fit_metadata=delta_e_fit_metadata,
        )
        if data.get("environment"):
            model.environment = dict(data["environment"])
        if data.get("entries"):
            from kmcpy.io.neb.entry import NEBEntry

            model.entries = [NEBEntry.from_dict(entry) for entry in data["entries"]]
        if data.get("fit_report"):
            model.fit_report = FitReport.from_dict(data["fit_report"])
        return model


@dataclass
class PartPayload:
    """One serialized part of an ``LCEBarrierModel`` file (``"kra"`` or ``"delta_e"``).

    An LCE part stores its cluster space (``lce``) and fitted ``parameters``;
    any other ``PropertyModel`` (only as the ``delta_e`` part) stores its own
    payload under ``model``. ``from_dict`` validates the payload.
    """

    part: str
    fit_metadata: dict[str, Any] | None = None
    lce: dict[str, Any] | None = None
    parameters: dict[str, Any] | None = None
    model: dict[str, Any] | None = None
    model_type: str | None = None

    @classmethod
    def from_model(cls, model, fit_metadata, part: str) -> "PartPayload":
        if isinstance(model, LocalClusterExpansion):
            if model.keci is None or model.empty_cluster is None:
                raise ValueError(
                    f"Cannot serialize '{part}' model: missing fitted parameters "
                    "(expected attributes 'keci' and 'empty_cluster')."
                )
            parameters = {
                "keci": model.keci,
                "empty_cluster": model.empty_cluster,
                "orbit_fingerprints": model.get_orbit_fingerprints(),
            }
            if model.local_environment_hash is not None:
                parameters["local_environment_hash"] = model.local_environment_hash
            return cls(part, fit_metadata, lce=model.as_dict(), parameters=parameters)
        if not callable(getattr(model, "as_dict", None)):
            raise ValueError(f"Cannot serialize '{part}' model: missing as_dict().")
        return cls(part, fit_metadata, model=model.as_dict(), model_type=getattr(model, "MODEL_TYPE", None))

    def as_dict(self) -> dict[str, Any]:
        if self.lce is not None:
            return {"lce": self.lce, "parameters": self.parameters, "fit_metadata": self.fit_metadata}
        return {
            "model_type": self.model_type,
            "model": self.model,
            "fit_metadata": self.fit_metadata,
            "delta_convention": "after_minus_before",
            "units": "meV",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], part: str, lce_only: bool = False) -> "PartPayload":
        if not isinstance(data, dict):
            raise ValueError(f"LCE barrier submodel '{part}' must be an object")
        if "lce" in data or lce_only:
            if not isinstance(data.get("lce"), dict):
                raise ValueError(f"LCE barrier submodel '{part}' must contain object key 'lce'")
            parameters = data.get("parameters")
            if not isinstance(parameters, dict):
                raise ValueError(f"LCE barrier submodel '{part}' must contain object key 'parameters'")
            if "keci" not in parameters or "empty_cluster" not in parameters:
                raise ValueError(
                    f"LCE barrier submodel '{part}.parameters' must contain keys 'keci' and 'empty_cluster'"
                )
            return cls(part, data.get("fit_metadata"), lce=data["lce"], parameters=parameters)
        if not isinstance(data.get("model"), dict):
            raise ValueError(f"LCE barrier {part} model must contain object key 'model'")
        payload = data["model"]
        if not payload.get("@module") or not payload.get("@class"):
            raise ValueError(f"{part} model payload must include '@module' and '@class'")
        return cls(part, data.get("fit_metadata"), model=payload, model_type=data.get("model_type"))

    def to_model(self):
        """The part as a model (an LCE part gets ``target=part``)."""
        if self.lce is not None:
            model = LocalClusterExpansion.from_dict(self.lce)
            model.set_parameters(self.parameters)
            model.target = self.part
            return model
        name = f"{self.model['@module']}.{self.model['@class']}"
        model_cls = model_class_for_payload(self.model)
        if not callable(getattr(model_cls, "from_dict", None)):
            raise ValueError(f"{self.part} model class '{name}' must provide from_dict().")
        model = model_cls.from_dict(self.model)
        if not isinstance(model, PropertyModel):
            raise TypeError(f"{self.part} model '{name}' must be a PropertyModel.")
        return model


def _hop_active_sites(lattice_structure, center_label: str, target_labels) -> tuple[int, int]:
    """Active indices of the first ``center_label`` site and its nearest site with a ``target_labels`` label."""
    lattice_structure.template_site_index(center_label)  # the label exists
    active = lattice_structure.active_site_order.active_structure()
    labels = [site.properties.get("label") for site in active]
    if center_label not in labels:
        raise ValueError(f"The {center_label!r} sites are fixed, so no hop starts there")
    start = labels.index(center_label)
    targets = [index for index, label in enumerate(labels) if label in target_labels and index != start]
    if not targets:
        raise ValueError(f"No active site labelled {list(target_labels)} in this lattice")
    return start, min(targets, key=lambda index: active.get_distance(start, index))


def _per_part(value, part: str):
    """``value[part]`` if ``value`` is a ``{"kra": ..., "delta_e": ...}`` mapping, else ``value``."""
    if isinstance(value, Mapping) and value and set(value) <= set(PART_TARGETS):
        return value.get(part)
    return value
