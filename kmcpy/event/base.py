"""Events: instructions for what can happen in a simulation.

An event says which sites change, and which other sites its rate depends
on. It is pure data and computes nothing: rates come from the model, and the
occupation decides whether and which way an event can happen.

``Event`` is the (experimental) base class; ``HopEvent`` is the two-site
reversible hop that ``HopEvents`` generates.
"""

from monty.serialization import dumpfn, loadfn
import logging
import numpy as np
from dataclasses import dataclass

logger = logging.getLogger(__name__)
logging.getLogger('numba').setLevel(logging.WARNING)


class Event:
    """Base class of events (experimental).

    An event changes the sites in ``site_indices`` and its rate may also
    depend on the sites in ``local_site_indices`` (compact active-site
    indices). Events are reversible: the occupation decides the direction.
    """

    @property
    def site_indices(self) -> tuple:
        """The sites the event changes."""
        raise NotImplementedError


@dataclass
class HopEvent(Event):
    """A hop between two sites: one holds the mobile species, the other a vacancy.

    Attributes:
        mobile_site_indices (tuple): the two end sites (compact active-site
            indices). Which one holds the mobile species depends on the
            occupation, so the event can happen either way.
        local_site_indices (tuple): the other sites around the hop whose
            occupation its rate may depend on, in the order models read them.
    """

    mobile_site_indices: tuple
    local_site_indices: tuple

    @property
    def site_indices(self) -> tuple:
        return tuple(self.mobile_site_indices)

    def as_dict(self):
        return {
            "mobile_site_indices": self.mobile_site_indices,
            "local_site_indices": self.local_site_indices,
        }

    def to(self, filename: str):
        logger.info("Saving: %s", filename)
        dumpfn(self.as_dict(), filename, indent=4)

    @classmethod
    def from_file(cls, filename: str):
        logger.info("Loading: %s", filename)
        return cls.from_dict(loadfn(filename, cls=None))

    @classmethod
    def from_dict(cls, event_dict: dict):
        """Create a hop from a dictionary (event files before 0.5 use ``mobile_ion_indices`` / ``local_env_indices``)."""
        mobile = event_dict.get("mobile_site_indices", event_dict.get("mobile_ion_indices", ()))
        local = event_dict.get("local_site_indices", event_dict.get("local_env_indices", ()))
        return cls(tuple(mobile), tuple(local))


class EventLibrary:
    """
    A library of events, which can be used to store and manage multiple Event objects.

    Attributes:
        events (list): List of Event objects
        event_dependencies (list): 2D list where event_dependencies[i] contains indices of events
                                 that depend on event i (need to be updated when event i is executed).
                                 Dependencies are determined based on shared active-site indices.
        site_to_events (dict): Mapping from active-site index to list of event indices
                              that involve that site

    Note: All indices (mobile_site_indices and local_site_indices) are active-site indices,
    despite the misleading name of local_site_indices.
    """

    def __init__(self):
        self.events = []
        self.event_dependencies = None
        self.site_to_events = {}
        self.index_metadata = None

    def add_event(self, event):
        """Add an event to the library and update site mappings."""
        event_index = len(self.events)
        self.events.append(event)

        # Update site to events mapping using active-site indices
        # mobile_site_indices and local_site_indices
        # all contain active-site indices
        sites_involved = []
        # Add mobile ion indices
        for site in event.mobile_site_indices:
            sites_involved.append(site)
        # Add local environment indices
        for site in event.local_site_indices:
            sites_involved.append(site)

        for site in sites_involved:
            if site not in self.site_to_events:
                self.site_to_events[site] = []
            self.site_to_events[site].append(event_index)

    def set_index_metadata(self, active_site_order):
        """Attach active-site order metadata to this event library."""
        self.index_metadata = active_site_order.as_dict()
        self._validate_event_indices(active_site_order)

    def validate_index_metadata(self, active_site_order):
        """Validate that event indices use the provided active-site index space."""
        if self.index_metadata is None:
            raise ValueError(
                "Event library is missing active-site order metadata. "
                "Regenerate events with site_mapping."
            )
        active_site_order.assert_same_order(self.index_metadata)
        self._validate_event_indices(active_site_order)

    def _validate_event_indices(self, active_site_order):
        count = active_site_order.active_site_count
        for field_name in ("mobile_site_indices", "local_site_indices"):
            lengths = np.fromiter((len(getattr(event, field_name)) for event in self.events), dtype=np.int64, count=len(self.events))
            flat = np.fromiter(
                (int(site) for event in self.events for site in getattr(event, field_name)),
                dtype=np.int64,
                count=int(lengths.sum()),
            )
            bad = np.flatnonzero((flat < 0) | (flat >= count))
            if len(bad):
                event_index = int(np.searchsorted(np.cumsum(lengths), bad[0], side="right"))
                invalid = [int(site) for site in getattr(self.events[event_index], field_name) if not 0 <= int(site) < count]
                raise IndexError(
                    f"events[{event_index}].{field_name} contains indices outside the active-site range: {invalid}"
                )

    def get_event(self, index):
        return self.events[index]

    def __len__(self):
        return len(self.events)

    def __getitem__(self, index):
        return self.get_event(index)

    def __str__(self):
        return f"EventLibrary with {len(self.events)} events"

    def generate_event_dependencies(self, rate_sites=None):
        """Find, for each event, the events whose rates change when it happens.

        An event changes the occupation of its own end sites
        (``mobile_site_indices``), so event ``j`` depends on event ``i`` if
        ``j``'s rate uses one of ``i``'s end sites. By default an event's
        rate uses its end sites and ``local_site_indices``; ``rate_sites``
        (one site list per event) widens that, e.g. for a site-energy model
        whose interactions reach beyond the local environment.

        All indices are active-site indices. The result is stored as
        ``event_dependencies`` (``event_dependencies[i]`` lists the events to
        update after event ``i``, including ``i`` itself).
        """
        n_events = len(self.events)
        if rate_sites is None:
            rate_sites = [(*event.mobile_site_indices, *event.local_site_indices) for event in self.events]
        if len(rate_sites) != n_events:
            raise ValueError("rate_sites needs one site list per event")
        # Pairs (site, event using it), then, per event, the events using its end sites.
        lengths = np.fromiter((len(sites) for sites in rate_sites), dtype=np.int64, count=n_events)
        site_of_use = np.fromiter((int(site) for sites in rate_sites for site in sites), dtype=np.int64, count=int(lengths.sum()))
        event_of_use = np.repeat(np.arange(n_events, dtype=np.int64), lengths)
        order = np.lexsort((event_of_use, site_of_use))
        site_of_use, event_of_use = site_of_use[order], event_of_use[order]
        n_sites = int(site_of_use.max()) + 1 if len(site_of_use) else 0
        site_offsets = np.zeros(n_sites + 1, dtype=np.int64)
        np.add.at(site_offsets, site_of_use + 1, 1)
        site_offsets = np.cumsum(site_offsets)

        end_lengths = np.fromiter((len(event.mobile_site_indices) for event in self.events), dtype=np.int64, count=n_events)
        end_sites = np.fromiter(
            (int(site) for event in self.events for site in event.mobile_site_indices), dtype=np.int64, count=int(end_lengths.sum())
        )
        end_event = np.repeat(np.arange(n_events, dtype=np.int64), end_lengths)
        inside = end_sites < n_sites
        end_sites, end_event = end_sites[inside], end_event[inside]
        starts, stops = site_offsets[end_sites], site_offsets[end_sites + 1]
        counts = stops - starts
        # For each (event, end site): every event using that site.
        owner = np.repeat(end_event, counts)
        positions = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(int(counts.sum()), dtype=np.int64)
        pairs = np.unique(owner * n_events + event_of_use[positions])
        rows = pairs // n_events
        columns = pairs % n_events
        offsets = np.searchsorted(rows, np.arange(n_events + 1, dtype=np.int64))
        self.event_dependencies = [columns[offsets[i]:offsets[i + 1]].tolist() for i in range(n_events)]
        self._dependency_rows_cache = None
        logger.info("Event dependencies generated for %d events", len(self.event_dependencies))
        return self.event_dependencies

    def get_dependent_events(self, event_index):
        """
        Get all event indices that depend on the given event (need to be updated when it's executed).

        Args:
            event_index (int): Index of the event that was executed.

        Returns:
            list: List of event indices that depend on the given event.
        """
        if self.event_dependencies is None:
            logger.warning("Event dependencies not generated. Call generate_event_dependencies() first.")
            return []

        dependency_rows = self._python_dependency_rows()
        if event_index >= len(dependency_rows):
            logger.error("Event index %d out of range", event_index)
            return []

        return list(dependency_rows[event_index])

    def _python_dependency_rows(self) -> tuple[tuple[int, ...], ...]:
        """Return dependency rows as plain Python tuples, cached per matrix.

        Indexing a ``numba.typed.List`` from Python is slow, and KMC reads one
        dependency row on every step.
        """
        cache = getattr(self, "_dependency_rows_cache", None)
        if cache is not None and cache[0] is self.event_dependencies:
            return cache[1]
        rows = tuple(
            tuple(int(index) for index in row) for row in self.event_dependencies
        )
        self._dependency_rows_cache = (self.event_dependencies, rows)
        return rows

    def dependency_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Dependencies as ``(offsets, indices)`` ``int64`` arrays (CSR), cached per matrix.

        The events to update after event ``i`` are
        ``indices[offsets[i]:offsets[i + 1]]``. KMC steps, Python and
        compiled, read them from here without building a new array per step.
        """
        if self.event_dependencies is None:
            raise ValueError("Event dependencies not generated. Call generate_event_dependencies() first.")
        cache = getattr(self, "_dependency_arrays_cache", None)
        if cache is not None and cache[0] is self.event_dependencies:
            return cache[1]
        rows = self._python_dependency_rows()
        offsets = np.zeros(len(rows) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(row) for row in rows])
        indices = np.array([index for row in rows for index in row], dtype=np.int64)
        self._dependency_arrays_cache = (self.event_dependencies, (offsets, indices))
        return offsets, indices

    def as_dict(self):
        """Convert EventLibrary to dictionary for serialization."""
        # Convert numba Lists to regular Python lists for JSON serialization
        event_dependencies_serializable = None
        if self.event_dependencies is not None:
            event_dependencies_serializable = [[int(idx) for idx in row] for row in self.event_dependencies]

        return {
            "events": [event.as_dict() for event in self.events],
            "event_dependencies": event_dependencies_serializable,
            "site_to_events": {str(k): v for k, v in self.site_to_events.items()},
            "index_metadata": self.index_metadata,
        }

    def to(self, filename):
        """Write EventLibrary to a serialized event file."""
        if self.index_metadata is None:
            raise ValueError(
                "Event library cannot be saved without active-site order metadata"
            )
        logger.info("Saving EventLibrary to: %s", filename)
        dumpfn(self.as_dict(), filename, indent=4)

    @classmethod
    def from_dict(cls, data):
        """Create EventLibrary from dictionary."""
        from kmcpy.structure.active_site_order import ActiveSiteOrder

        if data.get("index_metadata") is None:
            raise ValueError(
                "Event library is missing active-site order metadata. "
                "Regenerate events with site_mapping."
            )

        event_lib = cls()
        event_lib.index_metadata = data["index_metadata"]
        active_site_order = ActiveSiteOrder.from_dict(event_lib.index_metadata)

        # Load events
        for event_dict in data["events"]:
            event = HopEvent.from_dict(event_dict)
            event_lib.events.append(event)
        event_lib._validate_event_indices(active_site_order)

        # Load event dependencies if present.
        if data.get("event_dependencies"):
            event_lib.event_dependencies = [[int(index) for index in row] for row in data["event_dependencies"]]

        # Load site to events mapping (convert string keys back to integers)
        site_to_events_data = data.get("site_to_events", {})
        event_lib.site_to_events = {int(k): v for k, v in site_to_events_data.items()}

        return event_lib


    @classmethod
    def from_file(cls, filename):
        """Load EventLibrary from a serialized event file."""
        logger.info("Loading EventLibrary from: %s", filename)
        data = loadfn(filename, cls=None)

        # Handle both old format (list of events) and new format (dict with events and deps)
        if isinstance(data, list):
            raise ValueError(
                "Legacy list-format event files are no longer supported. "
                "Regenerate events with active-site order metadata."
            )
        else:
            # Bundled format - use from_dict method which loads embedded dependencies
            event_lib = cls.from_dict(data)

            if event_lib.has_event_dependencies():
                logger.info("Loaded bundled event format with %d events and embedded dependencies",
                           len(event_lib.events))
            else:
                # No embedded deps, regenerate them
                logger.info("Loaded bundled event format without dependencies, regenerating...")
                event_lib.generate_event_dependencies()

        return event_lib

    def clear_event_dependencies(self):
        """Clear the event dependency matrix cache. Call this if events are modified."""
        self.event_dependencies = None
        logger.debug("Event dependency matrix cache cleared")

    def has_event_dependencies(self):
        """Check if event dependency matrix is generated and stored."""
        return self.event_dependencies is not None

    def get_event_dependencies_info(self):
        """Get information about the stored event dependency matrix."""
        if not self.has_event_dependencies():
            return {"status": "not_generated", "message": "Event dependency matrix not generated"}

        return {
            "status": "generated",
            "num_events": len(self.event_dependencies),
            "total_dependencies": sum(len(row) for row in self.event_dependencies),
            "memory_usage": "stored in class as numba.typed.List"
        }

    def get_events_involving_site(self, site_index):
        """
        Get all events that involve a specific site.

        Args:
            site_index (int): The site index to search for.

        Returns:
            list: List of event indices that involve the given site.
        """
        return self.site_to_events.get(site_index, [])

    def get_dependency_statistics(self):
        """
        Get statistics about the event dependency matrix for analysis.

        Returns:
            dict: Dictionary containing dependency matrix statistics.
        """
        if self.event_dependencies is None:
            return {"error": "Event dependency matrix not generated"}

        total_dependencies = sum(len(row) for row in self.event_dependencies)
        max_dependencies = max(len(row) for row in self.event_dependencies) if self.event_dependencies else 0
        min_dependencies = min(len(row) for row in self.event_dependencies) if self.event_dependencies else 0
        avg_dependencies = total_dependencies / len(self.event_dependencies) if self.event_dependencies else 0

        return {
            "total_events": len(self.events),
            "total_dependencies": total_dependencies,
            "max_dependencies_per_event": max_dependencies,
            "min_dependencies_per_event": min_dependencies,
            "avg_dependencies_per_event": avg_dependencies,
            "dependency_density": total_dependencies / (len(self.events) ** 2) if self.events else 0
        }
