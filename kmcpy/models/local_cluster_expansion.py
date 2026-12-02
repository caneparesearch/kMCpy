#!/usr/bin/env python
"""
This module provides classes and functions to build a Local Cluster Expansion (LCE) model for kinetic Monte Carlo (KMC) simulations, particularly for ionic conductors such as NaSICON materials. The main class, `LocalClusterExpansion`, reads a crystal structure file (e.g., CIF format), processes the structure to define a local migration unit, and generates clusters (points, pairs, triplets, quadruplets) within a specified cutoff. The clusters are grouped into orbits based on symmetry, and the resulting model can be serialized to JSON for use in KMC simulations.
"""
import numpy as np
import logging
import warnings
from kmcpy.io.neb import match_neb_entry
from kmcpy.models.base import PropertyModel
from kmcpy.event.hop import event_direction
from kmcpy.models.local_cluster_space import LocalClusterSpace
from kmcpy.models.fitting.lasso import fit_lce_coefficients, select_alpha
from kmcpy.models.fitting.report import PartFit
from kmcpy.models.lce_kernels import (
    EMPTY_SITE_BASIS_VALUES,
    LCEKernelInputs,
)

logger = logging.getLogger(__name__) 
logging.getLogger('pymatgen').setLevel(logging.WARNING)
logging.getLogger('numba').setLevel(logging.WARNING)

class LocalClusterExpansion(PropertyModel):
    """Local cluster expansion of a scalar (E_KRA or the energy change) around a hop.

    A cluster space (``LocalClusterSpace``: the local sites and their clusters)
    plus fitted coefficients (``keci``, ``empty_cluster``). Create it from a
    space, ``LocalClusterExpansion(space)``, or load it with
    ``from_dict``/``from_file``; then fit it (``fit_data``) or attach
    coefficients with ``set_parameters``. The space's fields and methods
    (``orbits``, ``correlations``, ...) are on ``cluster_space``.

    ``target`` says what the model predicts and so how its value depends on
    the hop direction: ``"kra"`` (E_KRA, the same both ways) or ``"delta_e"``
    (``E_after_hop - E_before_hop``, fitted in the event's own orientation;
    ``predict`` gives it for the direction the event would happen, so it
    changes sign with the direction).
    """

    #: Values of ``target``.
    TARGETS = ("kra", "delta_e")

    def __init__(
        self,
        cluster_space: LocalClusterSpace | None = None,
        name: str = "LocalClusterExpansion",
        target: str = "kra",
    ):
        super().__init__(name=name)
        self.name = name
        self.cluster_space = cluster_space
        self.target = target

        # Fitted parameters (from set_parameters()).
        self.keci: list[float] | None = None
        self.empty_cluster: float | None = None
        self.parameter_orbit_fingerprints: list[str] | None = None
        self.parameter_local_environment_hash: str | None = None
        self.parameter_local_site_order = None
        self._parameters = None

        # compute() cache; see _validate_keci_once().
        self._keci_cache = None

    @classmethod
    def build(cls, structure, *, target: str = "kra", name: str = "LocalClusterExpansion", **space_options):
        """An unfitted LCE on a new cluster space (see ``LocalClusterSpace.build`` for the options)."""
        return cls(LocalClusterSpace.build(structure, **space_options), name=name, target=target)

    def __setattr__(self, name, value):
        if name == "target" and value not in self.TARGETS:
            raise ValueError(f"target must be one of {self.TARGETS}, not {value!r}")
        object.__setattr__(self, name, value)

    @property
    def local_environment_hash(self) -> str | None:
        """Fingerprint of the ordered local environment (``None`` without a space)."""
        space = self.cluster_space
        return space.local_environment_hash if space is not None else None

    def get_orbit_fingerprints(self) -> list[str]:
        """Fingerprints of the cluster functions, in correlation-vector order ([] without a space)."""
        space = self.cluster_space
        return space.get_orbit_fingerprints() if space is not None else []

    def initialize_state(self, *, state, event_library=None, settings=None) -> None:
        """Check that the events have this model's local sites (see ``LocalClusterSpace.check_events``)."""
        if self.cluster_space is not None:
            self.cluster_space.check_events(
                event_library, state.lattice_structure.active_site_order, name=self.name
            )


    #: NEBEntry attribute each target is fitted to.
    ENTRY_TARGETS = {"kra": "e_kra", "delta_e": "delta_e"}

    def fit(self, entries, alpha: float | None = None, weights=None, names=None) -> PartFit:
        """Fit the coefficients to NEB entries and return a ``PartFit``.

        Each entry is read on this model's local sites
        (``kmcpy.io.neb.match_neb_entry``) and fitted to ``entry.e_kra``
        (``target="kra"``) or to ``entry.delta_e`` in the model's hop
        direction (``target="delta_e"``).

        Args:
            entries: ``NEBEntry`` objects of this model's kind of hop (at least 3).
            alpha: Lasso regularization; ``None`` chooses it by leave-one-out
                cross-validation.
            weights: Per-entry weights (default 1): ``{entry name: weight}``
                (unlisted entries keep 1) or a function ``entry -> weight``.
            names: Entry names for the report (default ``entry.name`` or ``#index``).
        """
        entries = list(entries)
        if len(entries) < 3:
            raise ValueError(f"fit needs at least 3 NEB entries, got {len(entries)}")
        if names is None:
            names = [entry.name or f"#{index}" for index, entry in enumerate(entries)]
        space = self.cluster_space
        matches = [match_neb_entry(space, entry) for entry in entries]
        correlation_matrix = np.array([space.correlations(states) for states, _ in matches])
        attribute = self.ENTRY_TARGETS[self.target]
        targets = np.array([
            getattr(entry, attribute) * (direction if self.target == "delta_e" else 1)
            for entry, (_, direction) in zip(entries, matches)
        ])
        if weights is None:
            weight_values = np.ones(len(entries))
        elif callable(weights):
            weight_values = np.array([float(weights(entry)) for entry in entries])
        else:
            unknown = sorted(set(weights) - set(names))
            if unknown:
                raise ValueError(f"weights name unknown entries: {unknown}")
            weight_values = np.array([float(weights.get(name, 1.0)) for name in names])

        symmetry = "symmetric" if self.target == "kra" else "antisymmetric"
        alpha_from_cv = alpha is None
        if alpha_from_cv:
            tie = space.tie_matrix(symmetry) if space.hop_swaps else None
            alpha = select_alpha(
                correlation_matrix if tie is None else correlation_matrix @ tie,
                targets,
                fit_intercept=not (tie is not None and symmetry == "antisymmetric"),
            )
        parameters, predicted, _ = self.fit_data(
            correlation_matrix, targets, weights=weight_values, alpha=float(alpha), symmetry=symmetry
        )
        return PartFit(
            part=self.target,
            target=attribute,
            alpha=float(alpha),
            alpha_from_cv=alpha_from_cv,
            names=list(names),
            targets=targets.tolist(),
            predicted=np.asarray(predicted, dtype=float).tolist(),
            weights=weight_values.tolist(),
            rmse=float(parameters.rmse),
            loocv=float(parameters.loocv),
            n_nonzero=int(np.count_nonzero(np.abs(parameters.keci) > 1e-8)),
            n_features=len(parameters.keci),
        )

    def fit_data(
        self,
        correlation_matrix,
        targets,
        *,
        alpha: float,
        weights=None,
        max_iter: int = 1000000,
        normalize: bool = True,
        symmetry: str | None = None,
    ):
        """Fit ECIs to target values in memory and attach them to this model.

        Args:
            correlation_matrix: ``(n_samples, n_features)`` correlation vectors
                of this model, one row per sample (see ``correlations``).
            targets: Target values in meV (E_KRA or site-energy differences).
            alpha: Lasso regularization strength.
            weights: Optional per-sample weights (default 1).
            symmetry: For a hop between identical sites: ``"symmetric"``
                (E_KRA, the same for the reversed hop) or ``"antisymmetric"``
                (an energy change, opposite for the reversed hop; no constant
                term). Ties the coefficients of reversed-hop partners.

        Returns:
            ``(parameters, predicted, targets)``.
        """
        tie = None
        if symmetry is not None and self.cluster_space is not None and self.cluster_space.hop_swaps:
            tie = self.cluster_space.tie_matrix(symmetry)
        parameters, predicted, actual = fit_lce_coefficients(
            correlation_matrix,
            targets,
            weights,
            alpha=alpha,
            max_iter=max_iter,
            normalize=normalize,
            fit_intercept=not (tie is not None and symmetry == "antisymmetric"),
            tie_matrix=tie,
            **self._fit_metadata(),
        )
        self.set_parameters(parameters)
        return parameters, predicted, actual

    def _fit_metadata(self) -> dict:
        """Orbit fingerprints and local-environment hash recorded with fitted ECIs."""
        metadata = {}
        space = self.cluster_space
        if space is None:
            return metadata
        orbit_fingerprints = space.orbit_fingerprints
        if orbit_fingerprints is None and space.orbits is not None:
            orbit_fingerprints = space.get_orbit_fingerprints()
        if orbit_fingerprints is not None:
            metadata["orbit_fingerprints"] = orbit_fingerprints
        if self.local_environment_hash is not None:
            metadata["local_environment_hash"] = str(self.local_environment_hash)
        return metadata


    # Keys written by as_dict(); from_dict() decodes exactly these.
    PAYLOAD_KEYS = frozenset({
        "name",
        "target",
        "basis",
        "orbits",
        "orbit_fingerprints",
        "cluster_site_indices",
        "center_site",
        "migration_unit_structure",
        "basis_site_state_counts",
        "correlation_basis_indices",
        "site_basis_values",
        "correlation_feature_metadata",
        "correlation_fingerprints",
        "feature_version",
        "local_site_order",
        "local_environment_signature",
        "local_environment_hash",
        "local_allowed_species",
        "fixed_species",
        "fixed_offsets",
        "symmetry_rotations",
        "reference_lattice",  # before 0.5; ignored
        "unit_cell",
        "hop",
        "hop_vector",
        "hop_operations",
        "hop_swaps",
    })
    # Older payload keys: renamed, or no longer used by the model.
    RENAMED_PAYLOAD_KEYS = {"MigrationUnit_structure": "migration_unit_structure"}
    UNUSED_PAYLOAD_KEYS = frozenset({"clusters", "template_structure"})


    @classmethod
    def from_dict(cls, data: dict):
        """Load a LocalClusterExpansion (its cluster space) from a dictionary payload."""
        data = cls._migrate_payload(data)
        return cls(
            LocalClusterSpace.from_dict(data),
            name=data.get("name") or cls.__name__,
            target=data.get("target", "kra"),
        )

    def as_dict(self):
        """Dictionary of the model: its name and its cluster space (coefficients are stored separately)."""
        payload = {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "name": self.name,
            "target": self.target,
        }
        space = self.cluster_space.as_dict()
        payload.update({key: value for key, value in space.items() if not key.startswith("@")})
        return payload

    def __str__(self):
        """String representation of the LocalClusterExpansion."""
        space = self.cluster_space
        lines = [
            f"LocalClusterExpansion: {self.name}",
            f"Number of orbits: {len(space.orbits) if space is not None and space.orbits is not None else 0}",
            f"Local environment sites: {space.n_sites if space is not None else 0}",
        ]
        if space is not None and space.center_site is not None:
            lines.append(
                f"Center site: {space.center_site.species} at {space.center_site.frac_coords}"
            )
        return "\n".join(lines)

    def __repr__(self):
        """Detailed representation of the LocalClusterExpansion."""
        space = self.cluster_space
        orbits = len(space.orbits) if space is not None and space.orbits is not None else 0
        return f"LocalClusterExpansion(orbits={orbits}, sites={space.n_sites if space is not None else 0})"

    @classmethod
    def _migrate_payload(cls, data: dict) -> dict:
        """Rename older payload keys and drop unused ones; warn about unknown keys."""
        migrated = {}
        unknown = []
        for key, value in data.items():
            key = cls.RENAMED_PAYLOAD_KEYS.get(key, key)
            if key.startswith("@") or key in cls.UNUSED_PAYLOAD_KEYS:
                continue
            if key not in cls.PAYLOAD_KEYS:
                unknown.append(key)
                continue
            migrated[key] = value
        if unknown:
            warnings.warn(
                f"Ignoring unknown LocalClusterExpansion payload keys: {sorted(unknown)}",
                UserWarning,
                stacklevel=3,
            )
        return migrated




    def _validate_parameter_orbits(
        self,
        keci,
        orbit_fingerprints=None,
        local_environment_hash=None,
    ) -> list[float]:
        """Validate that ECI values are aligned with this model's orbit order."""
        keci_values = list(keci)
        expected_orbit_fingerprints = self.get_orbit_fingerprints()
        if expected_orbit_fingerprints and len(keci_values) != len(expected_orbit_fingerprints):
            raise ValueError(
                "keci length does not match LocalClusterExpansion feature count: "
                f"{len(keci_values)} != {len(expected_orbit_fingerprints)}"
            )
        if expected_orbit_fingerprints and orbit_fingerprints is None:
            warnings.warn(
                "Parameter payload is missing orbit_fingerprints; keci values "
                "were only validated by length. Regenerate the parameter or "
                "model file to bind ECIs to orbit fingerprints.",
                UserWarning,
                stacklevel=3,
            )

        expected_local_environment_hash = self.local_environment_hash
        if expected_local_environment_hash and local_environment_hash is None:
            warnings.warn(
                "Parameter payload is missing local_environment_hash; keci "
                "values were not tied to a specific ordered local environment. "
                "Regenerate the parameter or model file with local-environment "
                "metadata.",
                UserWarning,
                stacklevel=3,
            )
        elif (
            expected_local_environment_hash
            and str(local_environment_hash) != str(expected_local_environment_hash)
        ):
            raise ValueError(
                "Parameter local_environment_hash does not match this "
                "LocalClusterExpansion local environment."
            )

        if orbit_fingerprints is not None:
            normalized_orbit_fingerprints = [str(value) for value in orbit_fingerprints]
            if len(normalized_orbit_fingerprints) != len(expected_orbit_fingerprints):
                raise ValueError(
                    "orbit_fingerprints length does not match "
                    "LocalClusterExpansion feature count: "
                    f"{len(normalized_orbit_fingerprints)} != "
                    f"{len(expected_orbit_fingerprints)}"
                )
            if normalized_orbit_fingerprints != expected_orbit_fingerprints:
                raise ValueError(
                    "Parameter orbit_fingerprints do not match this "
                    "LocalClusterExpansion orbit order."
                )
        return keci_values










    








    def predict(self, *, events, event_indices, state) -> np.ndarray:
        """Fitted values (meV) of ``events[i]`` for each ``i`` in ``event_indices``.

        Each value is ``keci . correlations + empty_cluster`` of the event's
        local sites (``local_site_indices``) in ``state``: E_KRA for
        ``target="kra"``; for ``target="delta_e"``, the energy change of the
        event for the direction it would happen from ``state`` (the fitted
        value times the hop direction, 0 for an event that cannot happen).
        """
        if not self.has_parameters():
            raise ValueError("No stored parameters found. Call set_parameters() or load_parameters_from_file() first.")
        correlation_count = self._validate_keci_once()
        occupations = state.occupations
        values = np.empty(len(event_indices), dtype=np.float64)
        corr = np.empty(correlation_count)
        for position, event_index in enumerate(event_indices):
            # Gather only the local sites; copying the full occupation vector
            # would make every evaluation O(N_sites).
            local = np.array([occupations[site] for site in events[event_index].local_site_indices])
            self.cluster_space.fill_correlations(corr, local)
            values[position] = np.inner(corr, self.keci) + self.empty_cluster
        if self.target == "delta_e":
            values *= [event_direction(occupations, events[index]) for index in event_indices]
        return values

    def _validate_keci_once(self) -> int:
        """Validate ``keci`` and return the correlation-vector length.

        ``compute`` runs for every dependent event on every KMC step, so the
        orbit-order validation is only repeated when ``keci``, its parameter
        metadata, or ``cluster_site_indices`` are reassigned.
        """
        orbit_fingerprints = self.parameter_orbit_fingerprints
        local_environment_hash = self.parameter_local_environment_hash
        cluster_site_indices = self.cluster_space.cluster_site_indices
        cache = self._keci_cache
        if (
            cache is not None
            and cache[0] is self.keci
            and cache[1] is orbit_fingerprints
            and cache[2] == local_environment_hash
            and cache[3] is cluster_site_indices
        ):
            return cache[4]

        self.keci = self._validate_parameter_orbits(
            self.keci,
            orbit_fingerprints,
            local_environment_hash,
        )
        correlation_count = len(cluster_site_indices)
        self._keci_cache = (
            self.keci,
            orbit_fingerprints,
            local_environment_hash,
            cluster_site_indices,
            correlation_count,
        )
        return correlation_count

    def kernel_inputs(self) -> LCEKernelInputs:
        """Return this model's validated parameters as arrays for batch kernels."""
        correlation_count = self._validate_keci_once()
        space = self.cluster_space
        decorated = space.is_decorated()
        orbit_offsets, cluster_offsets, sites, basis = space.flat_cluster_indices(
            space.correlation_basis_indices if decorated else None
        )
        site_basis_values = space.site_basis_values if decorated else EMPTY_SITE_BASIS_VALUES
        return LCEKernelInputs(
            decorated,
            correlation_count,
            orbit_offsets,
            cluster_offsets,
            sites,
            basis,
            np.asarray(site_basis_values, dtype=np.float64),
            np.asarray(self.keci, dtype=np.float64),
            float(self.empty_cluster),
        )

    def has_parameters(self) -> bool:
        """Return whether fitted ``keci`` and ``empty_cluster`` are set."""
        return self.keci is not None and self.empty_cluster is not None

    def set_parameters(self, parameters):
        """
        Set fitted parameters for this LocalClusterExpansion model.
        
        Args:
            parameters: LCEModelParameters object or dict containing keci and empty_cluster
        """
        from kmcpy.models.parameters import LCEModelParameters
        
        if isinstance(parameters, LCEModelParameters):
            keci = parameters.keci
            empty_cluster = parameters.empty_cluster
            orbit_fingerprints = getattr(parameters, "orbit_fingerprints", None)
            local_environment_hash = getattr(parameters, "local_environment_hash", None)
            local_site_order = getattr(parameters, "local_site_order", None)
        elif isinstance(parameters, dict):
            keci = parameters['keci']
            empty_cluster = parameters['empty_cluster']
            orbit_fingerprints = parameters.get("orbit_fingerprints")
            local_environment_hash = parameters.get("local_environment_hash")
            local_site_order = parameters.get("local_site_order")
        else:
            raise TypeError("Parameters must be LCEModelParameters object or dict")

        self.keci = self._validate_parameter_orbits(
            keci,
            orbit_fingerprints,
            local_environment_hash,
        )
        self.empty_cluster = empty_cluster
        self.parameter_orbit_fingerprints = (
            [str(value) for value in orbit_fingerprints]
            if orbit_fingerprints is not None
            else self.get_orbit_fingerprints()
        )
        self.parameter_local_environment_hash = (
            str(local_environment_hash)
            if local_environment_hash is not None
            else self.local_environment_hash
        )
        self.parameter_local_site_order = local_site_order
        self._parameters = parameters
        
        logger.info(f"Parameters set for LocalClusterExpansion: keci length={len(self.keci)}, empty_cluster={self.empty_cluster}")

    def load_parameters_from_file(self, filename: str):
        """
        Load fitted parameters from a JSON file.
        
        Args:
            filename: Path to the JSON file containing LCE parameters
        """
        from kmcpy.models.parameters import LCEModelParameters
        
        parameters = LCEModelParameters.from_file(filename)
        self.set_parameters(parameters)

    



    








