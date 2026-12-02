"""Barriers from local cluster expansions: ``E_a = E_KRA + Delta E / 2`` (``LCEBarrierModel``).

The model combines a KRA model with an optional energy-change model, and is
the entry of the LCE workflow (``build``, ``fit``, ``hop_events``,
``endpoint_pairs``).

Author: Zeyu Deng
"""

import logging
from datetime import datetime
from typing import Any, Callable, Mapping, Optional, Sequence, TYPE_CHECKING
import numpy as np

from kmcpy.models.base import BarrierModel, CompiledRates, Model, PropertyModel, MODEL_FILETYPE, require_model_type
from kmcpy.models.registry import model_class_for_payload
from kmcpy.models.lce_kernels import LCEKernelInputs, lce_barrier_rates
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.local_cluster_space import LocalClusterSpace, center_site_index, cluster_cutoff_list
from kmcpy.models.fitting.fitter import LCEFitter
from kmcpy.models.fitting.report import FitReport, PartFit
from kmcpy.event import Event
from kmcpy.event.generators import hop_target_labels
from kmcpy.event.hop import DEFAULT_HOP_STATE_CODES
from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
from kmcpy.structure.species import species_label
from kmcpy.structure.state import SimulationState
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K

if TYPE_CHECKING:
    from kmcpy.simulator.settings import SimulationSettings

logger = logging.getLogger(__name__)

# Model parts fitted by LCEBarrierModel.fit and the NEBEntry value each is fitted to.
PART_TARGETS = {"kra": "e_kra", "delta_e": "delta_e"}
# Payload key of the energy-change part ("site" before 0.5).
DELTA_E_KEY = "delta_e"
# Alphas tried when fit() chooses alpha by leave-one-out cross-validation.
ALPHA_GRID = np.logspace(-3, 2, 26)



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
                spaces[sizes] = LocalClusterSpace.from_lattice_structure(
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
        ``enumerate_options`` go to ``LocalEnvironmentEnumerator.enumerate``,
        e.g. ``variable_species=["Si", "P"]``, ``species_counts=...``,
        ``max_results=20``. With ``unique=True`` pairs that are the same NEB
        calculation by symmetry are merged into one, whose
        ``metadata["equivalent_pairs"]`` counts them.
        """
        from kmcpy.structure.local_environment_enumerator import LocalEnvironmentEnumerator

        if self.environment is None:
            raise ValueError("This model does not record its hop; build it with LCEBarrierModel.build(...)")
        env = self.environment
        enumerator = LocalEnvironmentEnumerator(lattice_structure)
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

        parts = {"kra": self.kra_model}
        if isinstance(self.delta_e_model, LocalClusterExpansion):
            parts["delta_e"] = self.delta_e_model
        results = {}
        for part, model in parts.items():
            matches = [model.match_neb_entry(entry) for _, entry in used]
            correlation_matrix = np.array([model.correlations(states) for states, _ in matches])
            targets = np.array([
                getattr(entry, PART_TARGETS[part]) * (direction if part == "delta_e" else 1)
                for (_, entry), (_, direction) in zip(used, matches)
            ])
            part_weights = _entry_weights(_per_part(weights, part), used, names)
            part_alpha = _per_part(alpha, part)
            symmetry = "symmetric" if part == "kra" else "antisymmetric"
            alpha_from_cv = part_alpha is None
            if alpha_from_cv:
                tied = model.cluster_space is not None and bool(model.cluster_space.hop_swaps)
                tie = model.cluster_space.tie_matrix(symmetry) if tied else None
                part_alpha = _select_alpha(
                    correlation_matrix if tie is None else correlation_matrix @ tie,
                    targets,
                    fit_intercept=not (tied and symmetry == "antisymmetric"),
                )
            parameters, predicted, _ = model.fit_data(
                correlation_matrix, targets, weights=part_weights, alpha=float(part_alpha), symmetry=symmetry
            )
            results[part] = PartFit(
                part=part,
                target=PART_TARGETS[part],
                alpha=float(part_alpha),
                alpha_from_cv=alpha_from_cv,
                names=[name for name, _ in used],
                targets=targets.tolist(),
                predicted=np.asarray(predicted, dtype=float).tolist(),
                weights=part_weights.tolist(),
                rmse=float(parameters.rmse),
                loocv=float(parameters.loocv),
                n_nonzero=int(np.count_nonzero(np.abs(parameters.keci) > 1e-8)),
                n_features=len(parameters.keci),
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
        """Initialize both parts, and the batched evaluator when both are plain LCEs."""
        for model in (self.kra_model, self.delta_e_model):
            if model is not None:
                model.initialize_state(state=state, event_library=event_library, settings=settings)
        self._batch_evaluator = _LCEBatchRateEvaluator.build(self, event_library=event_library, state=state)

    def apply_event(self, *, event: Event, state: SimulationState) -> None:
        """Commit an accepted event to both parts and the batched evaluator."""
        for model in (self.kra_model, self.delta_e_model):
            if model is not None:
                model.apply_event(event=event, state=state)
        evaluator = getattr(self, "_batch_evaluator", None)
        if evaluator is not None:
            evaluator.apply_event(event, state)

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
        evaluator = getattr(self, "_batch_evaluator", None)
        if evaluator is not None and evaluator.can_evaluate(self, events, state):
            return evaluator.compute(event_indices=event_indices, settings=settings, state=state)
        return super().compute_rates(events=events, event_indices=event_indices, settings=settings, state=state)

    def compiled_rates(self, *, events, settings, state) -> CompiledRates | None:
        """The batched rate kernel, when ``compute_rates`` uses it (see ``RateModel``)."""
        evaluator = getattr(self, "_batch_evaluator", None)
        if (
            evaluator is None
            or not evaluator.can_evaluate(self, events, state)
            or type(self).compute_rates is not LCEBarrierModel.compute_rates
            or type(self).apply_event is not LCEBarrierModel.apply_event
            or any(
                type(model).apply_event is not Model.apply_event
                for model in (self.kra_model, self.delta_e_model)
                if model is not None
            )
        ):
            return None
        return evaluator.compiled_rates(settings, state)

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
            "kra": self._submodel_as_dict(
                self.kra_model,
                fit_metadata=self.kra_fit_metadata,
                label="kra",
            ),
        }
        if self.delta_e_model is not None:
            data["delta_e"] = self._delta_e_model_as_dict(
                self.delta_e_model,
                fit_metadata=self.delta_e_fit_metadata,
                label="delta_e",
            )
        if self.environment is not None:
            data["environment"] = dict(self.environment)
        if self.entries:
            data["entries"] = [entry.as_dict() for entry in self.entries]
        if self.fit_report is not None:
            data["fit_report"] = self.fit_report.as_dict()

        self._validate_dict(data)
        return data

    @staticmethod
    def _parameter_payload(model: LocalClusterExpansion, label: str) -> dict:
        """Extract fitted parameters from one LCE submodel."""
        if getattr(model, "keci", None) is None or getattr(model, "empty_cluster", None) is None:
            raise ValueError(
                f"Cannot serialize '{label}' model: missing fitted parameters "
                "(expected attributes 'keci' and 'empty_cluster')."
            )
        parameters = {
            "keci": model.keci,
            "empty_cluster": model.empty_cluster,
            "orbit_fingerprints": model.get_orbit_fingerprints(),
        }
        if getattr(model, "local_environment_hash", None) is not None:
            parameters["local_environment_hash"] = model.local_environment_hash
        return parameters

    @classmethod
    def _submodel_as_dict(
        cls,
        model: LocalClusterExpansion,
        fit_metadata: dict[str, Any],
        label: str,
    ) -> dict[str, Any]:
        return {
            "lce": model.as_dict(),
            "parameters": cls._parameter_payload(model, label),
            "fit_metadata": fit_metadata,
        }

    @classmethod
    def _delta_e_model_as_dict(
        cls,
        model: Any,
        fit_metadata: dict[str, Any],
        label: str,
    ) -> dict[str, Any]:
        if isinstance(model, LocalClusterExpansion):
            return cls._submodel_as_dict(
                model,
                fit_metadata=fit_metadata,
                label=label,
            )
        if not callable(getattr(model, "as_dict", None)):
            raise ValueError(
                f"Cannot serialize '{label}' model: missing as_dict()."
            )
        return {
            "model_type": getattr(model, "MODEL_TYPE", None),
            "model": model.as_dict(),
            "fit_metadata": fit_metadata,
            "delta_convention": "after_minus_before",
            "units": "meV",
        }

    @staticmethod
    def _validate_submodel_payload(name: str, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise ValueError(f"LCE barrier submodel '{name}' must be an object")
        if "lce" not in data or not isinstance(data["lce"], dict):
            raise ValueError(
                f"LCE barrier submodel '{name}' must contain object key 'lce'"
            )

        parameters = data.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError(
                f"LCE barrier submodel '{name}' must contain object key "
                "'parameters'"
            )
        if "keci" not in parameters or "empty_cluster" not in parameters:
            raise ValueError(
                f"LCE barrier submodel '{name}.parameters' must contain "
                "keys 'keci' and 'empty_cluster'"
            )

    @staticmethod
    def _validate_delta_e_model_payload(data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise ValueError("LCE barrier submodel 'delta_e' must be an object")
        if "lce" in data:
            LCEBarrierModel._validate_submodel_payload("delta_e", data)
            return
        if "model" not in data or not isinstance(data["model"], dict):
            raise ValueError(
                "LCE barrier delta_e model must contain object key 'model'"
            )

    @classmethod
    def _validate_dict(cls, data: dict[str, Any]) -> None:
        """Validate a serialized LCEBarrierModel payload."""
        payload = require_model_type(data, cls.MODEL_TYPE, cls.LEGACY_MODEL_TYPES)
        if "kra" not in payload:
            raise ValueError("LCEBarrierModel payload must contain required key 'kra'")

        cls._validate_submodel_payload("kra", payload["kra"])
        delta_e_data = payload.get(DELTA_E_KEY, payload.get("site"))
        if delta_e_data is not None:
            cls._validate_delta_e_model_payload(delta_e_data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LCEBarrierModel":
        """Create a LCEBarrierModel from a serialized payload."""
        cls._validate_dict(data)

        kra_data = data["kra"]
        kra_model = LocalClusterExpansion.from_dict(kra_data["lce"])
        kra_model.set_parameters(kra_data["parameters"])

        delta_e_model = None
        delta_e_fit_metadata = None
        delta_e_data = data.get(DELTA_E_KEY, data.get("site"))  # "site" before 0.5
        if delta_e_data is not None:
            if "lce" in delta_e_data:
                delta_e_model = LocalClusterExpansion.from_dict(delta_e_data["lce"])
                delta_e_model.set_parameters(delta_e_data["parameters"])
                delta_e_model.target = "delta_e"
            else:
                delta_e_model = cls._delta_e_model_from_dict(delta_e_data)
            delta_e_fit_metadata = delta_e_data.get("fit_metadata")

        model = cls(
            delta_e_model=delta_e_model,
            kra_model=kra_model,
            kra_fit_metadata=kra_data.get("fit_metadata"),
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

    @staticmethod
    def _delta_e_model_from_dict(delta_e_data: dict[str, Any]):
        payload = delta_e_data["model"]
        module_path = payload.get("@module")
        class_name = payload.get("@class")
        if not module_path or not class_name:
            raise ValueError(
                "delta_e model payload must include '@module' and '@class'"
            )
        model_cls = model_class_for_payload(payload)
        if not callable(getattr(model_cls, "from_dict", None)):
            raise ValueError(
                f"delta_e model class '{module_path}.{class_name}' "
                "must provide from_dict()."
            )
        model = model_cls.from_dict(payload)
        if not isinstance(model, PropertyModel):
            raise TypeError(f"delta_e model '{module_path}.{class_name}' must be a PropertyModel.")
        return model

def _uses_default_lce_evaluation(model) -> bool:
    """Return whether ``model`` evaluates exactly like ``LocalClusterExpansion.predict``."""
    model_type = type(model)
    return (
        isinstance(model, LocalClusterExpansion)
        and model_type.predict is LocalClusterExpansion.predict
        and model.cluster_space is not None
        and type(model.cluster_space).fill_correlations is LocalClusterSpace.fill_correlations
        and model.has_parameters()
        and model.cluster_space.cluster_site_indices is not None
    )


# Largest number of environment configurations whose rates are stored (two
# float64 per configuration, so at most 16 MiB).
MAX_RATE_TABLE_ROWS = 1 << 20


def _kernel_inputs_key(model) -> tuple:
    """Objects that ``model.kernel_inputs()`` is built from, compared by identity."""
    space = model.cluster_space
    return (
        model.keci,
        model.empty_cluster,
        model.parameter_orbit_fingerprints,
        model.parameter_local_environment_hash,
        space,
        space.cluster_site_indices,
        space.correlation_basis_indices,
        space.site_basis_values,
    )


class _LCEBatchRateEvaluator:
    """Batched rate evaluation for an LCEBarrierModel of plain LCE parts.

    It keeps an ``int64`` copy of the active-site occupations, which is updated
    at the two hop endpoints in ``apply_event`` and fully resynchronized if
    the ``SimulationState`` object or its step counter changes unexpectedly.

    Rates are also stored per environment configuration and hop direction
    (see ``lce_barrier_rates``), because a rate depends on nothing else.
    The stored rates are dropped when the parameters (compared by identity,
    so assign new ``keci`` arrays rather than editing them in place), the
    temperature, or the attempt frequency change.
    """

    def __init__(self, kra_model, delta_e_model, events, state):
        self.kra_model = kra_model
        self.delta_e_model = delta_e_model
        self.events = events
        self.event_count = len(events)

        from_sites = np.empty(self.event_count, dtype=np.int64)
        to_sites = np.empty(self.event_count, dtype=np.int64)
        hop_codes = np.empty((self.event_count, 4), dtype=np.int64)
        env_offsets = np.zeros(self.event_count + 1, dtype=np.int64)
        env_sites = []
        for event_index, event in enumerate(events):
            from_site, to_site = event.mobile_site_indices
            from_sites[event_index] = int(from_site)
            to_sites[event_index] = int(to_site)
            hop_codes[event_index] = getattr(
                event, "hop_state_codes", DEFAULT_HOP_STATE_CODES
            )
            env_sites.extend(int(site) for site in event.local_site_indices)
            env_offsets[event_index + 1] = len(env_sites)
        self.from_sites = from_sites
        self.to_sites = to_sites
        self.hop_codes = hop_codes
        self.env_offsets = env_offsets
        self.env_sites = np.asarray(env_sites, dtype=np.int64)
        env_lengths = np.diff(env_offsets)
        self.env_length = (
            int(env_lengths[0])
            if len(env_lengths) and np.all(env_lengths == env_lengths[0])
            else None
        )
        self._inputs_key = None
        self._sync_occupations(state)

    @classmethod
    def build(cls, model, *, event_library, state):
        """Return an evaluator, or ``None`` when the model/events are not eligible."""
        if event_library is None or state is None:
            return None
        if not _uses_default_lce_evaluation(model.kra_model):
            return None
        if model.delta_e_model is not None and not _uses_default_lce_evaluation(
            model.delta_e_model
        ):
            return None
        events = getattr(event_library, "events", event_library)
        try:
            if any(len(event.mobile_site_indices) != 2 for event in events):
                return None
            return cls(model.kra_model, model.delta_e_model, events, state)
        except (TypeError, ValueError):
            return None

    def _sync_occupations(self, state) -> None:
        self.state = state
        self.occupations = np.asarray(state.occupations, dtype=np.int64).copy()
        self.state_step = state.step
        # Events only swap occupations, so the range of values stays the
        # same until the occupations are replaced.
        if len(self.occupations):
            code_min = int(self.occupations.min())
            code_base = int(self.occupations.max()) - code_min + 1
        else:
            code_min, code_base = 0, 1
        if (code_min, code_base) != getattr(self, "_code_range", None):
            self._code_range = (code_min, code_base)
            self._inputs_key = None  # start a new rate table

    def can_evaluate(self, model, events, state) -> bool:
        return (
            events is self.events
            and len(events) == self.event_count
            and model.kra_model is self.kra_model
            and model.delta_e_model is self.delta_e_model
            and state is not None
        )

    def apply_event(self, event, state) -> None:
        if state is not self.state:
            self._sync_occupations(state)
            return
        occupations = state.occupations
        for site in event.mobile_site_indices:
            self.occupations[site] = occupations[site]
        self.state_step = state.step

    def _kernel_arguments(self, settings) -> tuple:
        """Model and settings arguments of ``lce_barrier_rates``, rebuilt when they change."""
        attempt_frequency = float(settings.attempt_frequency)
        temperature = settings.temperature
        objects = _kernel_inputs_key(self.kra_model) + (
            () if self.delta_e_model is None else _kernel_inputs_key(self.delta_e_model)
        )
        runtime = (attempt_frequency, temperature)
        cached = self._inputs_key
        if (
            cached is not None
            and cached[1] == runtime
            and len(cached[0]) == len(objects)
            and all(old is new for old, new in zip(cached[0], objects))
        ):
            return cached[2]

        site_inputs = (
            self.delta_e_model.kernel_inputs()
            if self.delta_e_model is not None
            else LCEKernelInputs.empty()
        )
        code_min, code_base = self._code_range
        rows = None
        if self.env_length is not None and code_base ** self.env_length <= MAX_RATE_TABLE_ROWS:
            rows = code_base ** self.env_length
        rate_table = np.full((rows or 0, 2), np.nan)
        arguments = (
            *self.kra_model.kernel_inputs(),
            self.delta_e_model is not None,
            *site_inputs,
            attempt_frequency,
            float(BOLTZMANN_CONSTANT_MEV_PER_K * temperature),
            rate_table,
            np.int64(code_min),
            np.int64(code_base),
        )
        # Compared by identity, so the key keeps these objects alive.
        self._inputs_key = (objects, runtime, arguments)
        return arguments

    def compiled_rates(self, settings, state) -> CompiledRates:
        if state is not self.state or state.step != self.state_step:
            self._sync_occupations(state)
        arguments = (
            self.from_sites,
            self.to_sites,
            self.hop_codes,
            self.env_offsets,
            self.env_sites,
            *self._kernel_arguments(settings),
        )
        return CompiledRates(lce_barrier_rates, arguments, self.occupations, self._steps_applied)

    def _steps_applied(self, state) -> None:
        """Compiled steps updated ``self.occupations`` along with ``state``."""
        self.state = state
        self.state_step = state.step

    def compute(self, *, event_indices, settings, state) -> np.ndarray:
        kernel, arguments, occupations, _ = self.compiled_rates(settings, state)
        rates = np.empty(len(event_indices), dtype=np.float64)
        kernel(rates, np.asarray(event_indices, dtype=np.int64), occupations, *arguments)
        return rates


def _hop_active_sites(lattice_structure, center_label: str, target_labels) -> tuple[int, int]:
    """Active indices of the first ``center_label`` site and its nearest site with a ``target_labels`` label."""
    lattice_structure.site_index(center_label)  # the label exists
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


def _entry_weights(weights, used, names) -> np.ndarray:
    """One weight per used ``(name, entry)`` from a mapping by name, a function, or None."""
    if weights is None:
        return np.ones(len(used))
    if callable(weights):
        return np.array([float(weights(entry)) for _, entry in used])
    unknown = sorted(set(weights) - set(names))
    if unknown:
        raise ValueError(f"weights name unknown entries: {unknown}")
    return np.array([float(weights.get(name, 1.0)) for name, _ in used])


def _select_alpha(correlation_matrix, targets, fit_intercept: bool = True) -> float:
    """Alpha of ``ALPHA_GRID`` with the lowest leave-one-out RMSE (the larger one on ties)."""
    scores = [
        LCEFitter.leave_one_out_rmse(correlation_matrix, targets, alpha, 1000000, True, fit_intercept)
        for alpha in ALPHA_GRID
    ]
    best = min(scores)
    return float(max(alpha for alpha, score in zip(ALPHA_GRID, scores) if score <= best * (1 + 1e-6)))
