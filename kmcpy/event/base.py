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
from collections.abc import Sequence
from dataclasses import dataclass


def index_dtype(size: int) -> type:
    """``int32`` for indices ``0..size-1`` below 2**31, else ``int64``."""
    return np.int32 if size <= np.iinfo(np.int32).max else np.int64

logger = logging.getLogger(__name__)

# Upper bound on (event, dependent event) candidate pairs held at once while
# generating dependencies; bounds the temporary memory (about 40 bytes each).
DEPENDENCY_PAIRS_PER_BLOCK = 1_000_000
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
    """The hop events of a simulation, stored as arrays.

    ``mobile_site_indices`` is an ``(n, 2)`` array of the two end sites of
    each event; the local sites of event ``i`` are
    ``local_sites[local_offsets[i]:local_offsets[i + 1]]``. All indices are
    compact active-site indices. ``events`` gives the events as ``HopEvent``
    objects, made when first read (for Python models); compiled code reads
    the arrays. After ``generate_event_dependencies``,
    ``dependency_arrays()`` gives, for each event, the events whose rates
    change when it happens.

    Build a library with ``from_arrays`` (generators) or ``add_event`` (a few
    events by hand); events read from ``events`` are views and changing them
    does not change the library.
    """

    def __init__(self):
        self._pending: list[HopEvent] = []
        self._mobile = np.empty((0, 2), dtype=np.int32)
        self._local_offsets = np.zeros(1, dtype=np.int64)
        self._local_sites = np.empty(0, dtype=np.int32)
        self._events: EventList | None = None
        self.hop_codes: np.ndarray | None = None
        self._dependency_offsets: np.ndarray | None = None
        self._dependencies: np.ndarray | None = None
        self.index_metadata = None

    @classmethod
    def from_arrays(cls, mobile_site_indices, local_offsets, local_sites) -> "EventLibrary":
        """A library from arrays (see the class docstring)."""
        library = cls()
        mobile = np.asarray(mobile_site_indices).reshape(-1, 2)
        offsets = np.ascontiguousarray(local_offsets, dtype=np.int64)
        sites = np.asarray(local_sites).ravel()
        dtype = index_dtype(max(int(mobile.max(initial=0)), int(sites.max(initial=0))) + 1)
        mobile = np.ascontiguousarray(mobile, dtype=dtype)
        sites = np.ascontiguousarray(sites, dtype=dtype)
        if len(offsets) != len(mobile) + 1 or offsets[0] != 0 or offsets[-1] != len(sites) or np.any(np.diff(offsets) < 0):
            raise ValueError("local_offsets must start at 0, rise, and end at len(local_sites), one entry per event plus one")
        library._mobile, library._local_offsets, library._local_sites = mobile, offsets, sites
        return library

    def _flush(self) -> None:
        """Move events added with ``add_event`` into the arrays."""
        pending = self._pending
        if not pending:
            return
        self._pending = []
        mobile = np.array([event.mobile_site_indices for event in pending], dtype=np.int64).reshape(-1, 2)
        lengths = np.array([len(event.local_site_indices) for event in pending], dtype=np.int64)
        sites = np.fromiter(
            (int(site) for event in pending for site in event.local_site_indices), dtype=np.int64, count=int(lengths.sum())
        )
        mobile = np.concatenate([self._mobile, mobile])
        sites = np.concatenate([self._local_sites, sites])
        dtype = index_dtype(max(int(mobile.max(initial=0)), int(sites.max(initial=0))) + 1)
        self._mobile = mobile.astype(dtype, copy=False)
        self._local_offsets = np.concatenate([self._local_offsets, self._local_offsets[-1] + np.cumsum(lengths)])
        self._local_sites = sites.astype(dtype, copy=False)
        self._events = None
        self.hop_codes = None
        self._dependency_offsets = self._dependencies = None

    def add_event(self, event):
        """Add a hop event (two end sites) at the end of the library."""
        if len(event.mobile_site_indices) != 2:
            raise ValueError(f"A hop event has two end sites, got {tuple(event.mobile_site_indices)}")
        self._pending.append(event)

    @property
    def mobile_site_indices(self) -> np.ndarray:
        """The two end sites of every event, ``(n, 2)`` (``int32`` below 2**31 sites)."""
        self._flush()
        return self._mobile

    @property
    def local_offsets(self) -> np.ndarray:
        self._flush()
        return self._local_offsets

    @property
    def local_sites(self) -> np.ndarray:
        self._flush()
        return self._local_sites

    def local_site_indices(self, index: int) -> tuple:
        """The local sites of event ``index``."""
        offsets = self.local_offsets
        return tuple(self._local_sites[offsets[index]:offsets[index + 1]].tolist())

    def take(self, order) -> "EventLibrary":
        """A new library with events ``order`` (indices into this one), in that order.

        Index metadata is kept; hop codes and dependencies are not (they are
        recomputed by the engine).
        """
        order = np.asarray(order, dtype=np.int64).ravel()
        offsets = self.local_offsets
        lengths = offsets[order + 1] - offsets[order]
        new_offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        gather = np.repeat(offsets[order] - new_offsets[:-1], lengths) + np.arange(int(new_offsets[-1]), dtype=np.int64)
        library = EventLibrary.from_arrays(self._mobile[order], new_offsets, self._local_sites[gather])
        library.index_metadata = self.index_metadata
        return library

    def local_site_array(self) -> np.ndarray | None:
        """Local sites as an ``(n, k)`` array when every event has ``k`` of them, else ``None``."""
        lengths = np.diff(self.local_offsets)
        if len(lengths) and np.all(lengths == lengths[0]):
            return self._local_sites.reshape(len(lengths), int(lengths[0]))
        return None

    @property
    def events(self) -> "EventList":
        """The events as ``HopEvent`` objects, made when first read."""
        self._flush()
        if self._events is None:
            self._events = EventList(self)
        return self._events

    def set_hop_codes(self, hop_codes: np.ndarray) -> None:
        """Endpoint state codes of every event, ``(n, 4)`` (see ``kmcpy.event.hop.HopStateLookup``)."""
        hop_codes = np.asarray(hop_codes)
        if hop_codes.dtype.kind not in "iu":
            hop_codes = hop_codes.astype(np.int64)
        self.hop_codes = np.ascontiguousarray(hop_codes).reshape(len(self), 4)
        if self._events is not None:
            self._events._annotate_made()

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
        for field_name, flat, owner in (
            ("mobile_site_indices", self.mobile_site_indices.ravel(), np.repeat(np.arange(len(self)), 2)),
            ("local_site_indices", self.local_sites, np.repeat(np.arange(len(self)), np.diff(self.local_offsets))),
        ):
            bad = np.flatnonzero((flat < 0) | (flat >= count))
            if len(bad):
                event_index = int(owner[bad[0]])
                sites = self.mobile_site_indices[event_index] if field_name == "mobile_site_indices" else self.local_site_indices(event_index)
                invalid = [int(site) for site in sites if not 0 <= int(site) < count]
                raise IndexError(
                    f"events[{event_index}].{field_name} contains indices outside the active-site range: {invalid}"
                )

    def get_event(self, index):
        return self.events[index]

    def __len__(self):
        self._flush()
        return len(self._mobile)

    def __getitem__(self, index):
        return self.events[index]

    def __str__(self):
        return f"EventLibrary with {len(self)} events"

    def generate_event_dependencies(self, rate_sites=None):
        """Find, for each event, the events whose rates change when it happens.

        An event changes the occupation of its own end sites, so event ``j``
        depends on event ``i`` if ``j``'s rate uses one of ``i``'s end sites.
        By default an event's rate uses its end sites and local sites;
        ``rate_sites`` (one site list per event) widens that, e.g. for a
        site-energy model whose interactions reach beyond the local
        environment. The result (each row sorted, including the event itself)
        is read with ``dependency_arrays()`` or ``get_dependent_events``.
        """
        n_events = len(self)
        mobile = self.mobile_site_indices
        if rate_sites is None:
            lengths = 2 + np.diff(self.local_offsets)
            uses = np.empty(int(lengths.sum()), dtype=mobile.dtype)
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            uses[starts] = mobile[:, 0]
            uses[starts + 1] = mobile[:, 1]
            local_positions = np.ones(len(uses), dtype=bool)
            local_positions[starts] = local_positions[starts + 1] = False
            uses[local_positions] = self.local_sites
        else:
            if len(rate_sites) != n_events:
                raise ValueError("rate_sites needs one site list per event")
            lengths = np.fromiter((len(sites) for sites in rate_sites), dtype=np.int64, count=n_events)
            uses = np.fromiter((int(site) for sites in rate_sites for site in sites), dtype=np.int64, count=int(lengths.sum()))
        user = np.repeat(np.arange(n_events, dtype=index_dtype(n_events)), lengths)
        # Pairs (site, event using it), sorted by site, as a CSR table.
        # ``user`` already rises, so a stable sort by site keeps it sorted within each site.
        order = np.argsort(uses, kind="stable")
        uses, user = uses[order], user[order]
        del order
        n_sites = int(max(uses.max(initial=-1), mobile.max(initial=-1))) + 1
        site_offsets = np.concatenate([[0], np.cumsum(np.bincount(uses, minlength=n_sites))]).astype(np.int64)
        del uses
        # Row i: every event using one of i's end sites. Built for a block of
        # rows at a time so the (row, user) pairs never all exist at once.
        end_sites = mobile.astype(np.int64)
        starts, counts = site_offsets[end_sites], site_offsets[end_sites + 1] - site_offsets[end_sites]
        pairs_per_row = counts.sum(axis=1)
        block = max(1, int(DEPENDENCY_PAIRS_PER_BLOCK // max(int(pairs_per_row.max(initial=1)), 1)))
        row_counts = np.zeros(n_events, dtype=np.int64)
        blocks = []
        for first in range(0, n_events, block):
            last = min(first + block, n_events)
            block_starts, block_counts = starts[first:last].ravel(), counts[first:last].ravel()
            owner = np.repeat(np.repeat(np.arange(last - first, dtype=np.int64), 2), block_counts)
            positions = np.repeat(block_starts - np.cumsum(block_counts) + block_counts, block_counts)
            positions += np.arange(len(positions), dtype=np.int64)
            pairs = np.unique(owner * n_events + user[positions])
            row_counts[first:last] = np.bincount(pairs // n_events, minlength=last - first)
            blocks.append((pairs % n_events).astype(index_dtype(n_events)))
        self._dependencies = np.concatenate(blocks) if blocks else np.empty(0, dtype=index_dtype(n_events))
        self._dependency_offsets = np.concatenate([[0], np.cumsum(row_counts)]).astype(np.int64)
        logger.info("Event dependencies generated for %d events", n_events)

    def has_event_dependencies(self):
        """Whether ``generate_event_dependencies`` has run (since the events last changed)."""
        self._flush()
        return self._dependencies is not None

    def dependency_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Dependencies as ``(offsets, indices)`` arrays (CSR; offsets ``int64``, indices ``int32`` when they fit).

        The events to update after event ``i`` are
        ``indices[offsets[i]:offsets[i + 1]]``. Generated with the default
        sites on first use if ``generate_event_dependencies`` has not run.
        """
        if not self.has_event_dependencies():
            self.generate_event_dependencies()
        return self._dependency_offsets, self._dependencies

    def get_dependent_events(self, event_index):
        """The events whose rates change when event ``event_index`` happens."""
        offsets, indices = self.dependency_arrays()
        return indices[offsets[event_index]:offsets[event_index + 1]].tolist()

    def get_dependency_statistics(self):
        """Number of dependencies per event: total, max, min, mean."""
        counts = np.diff(self.dependency_arrays()[0])
        return {
            "total_events": len(self),
            "total_dependencies": int(counts.sum()),
            "max_dependencies_per_event": int(counts.max(initial=0)),
            "min_dependencies_per_event": int(counts.min(initial=0)),
            "avg_dependencies_per_event": float(counts.mean()) if len(counts) else 0.0,
        }

    def as_dict(self):
        """The events as arrays (lists) with their active-site order metadata.

        Dependencies are not stored: they depend on the model's sites
        (``generate_event_dependencies``) and are quick to recompute.
        """
        return {
            "mobile_site_indices": self.mobile_site_indices.tolist(),
            "local_offsets": self.local_offsets.tolist(),
            "local_sites": self.local_sites.tolist(),
            "index_metadata": self.index_metadata,
        }

    def to(self, filename):
        """Write the library to an event file (JSON)."""
        if self.index_metadata is None:
            raise ValueError("Event library cannot be saved without active-site order metadata")
        logger.info("Saving EventLibrary to: %s", filename)
        dumpfn(self.as_dict(), filename)

    @classmethod
    def from_dict(cls, data):
        """Read ``as_dict`` output; event files before 0.5 (a list of event dictionaries) load too."""
        from kmcpy.structure.active_site_order import ActiveSiteOrder

        if data.get("index_metadata") is None:
            raise ValueError(
                "Event library is missing active-site order metadata. "
                "Regenerate events with site_mapping."
            )
        if "events" in data:
            library = cls()
            for event_dict in data["events"]:
                library.add_event(HopEvent.from_dict(event_dict))
        else:
            library = cls.from_arrays(data["mobile_site_indices"], data["local_offsets"], data["local_sites"])
        library.index_metadata = data["index_metadata"]
        library._validate_event_indices(ActiveSiteOrder.from_dict(library.index_metadata))
        return library

    @classmethod
    def from_file(cls, filename):
        """Load a library from an event file."""
        logger.info("Loading EventLibrary from: %s", filename)
        data = loadfn(filename, cls=None)
        if isinstance(data, list):
            raise ValueError(
                "Legacy list-format event files are no longer supported. "
                "Regenerate events with active-site order metadata."
            )
        return cls.from_dict(data)


class EventList(Sequence):
    """The events of an ``EventLibrary`` as ``HopEvent`` objects, each made once when first read.

    Events get the library's ``hop_codes`` (as ``hop_state_codes``) when it
    has them.
    """

    def __init__(self, library: EventLibrary) -> None:
        self.library = library
        self._made: dict[int, HopEvent] = {}

    def __len__(self) -> int:
        return len(self.library._mobile)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        event = self._made.get(index)
        if event is None:
            if not 0 <= index < len(self):
                raise IndexError("event index out of range")
            library = self.library
            first, second = library._mobile[index].tolist()
            event = HopEvent((first, second), library.local_site_indices(index))
            if library.hop_codes is not None:
                event.hop_state_codes = tuple(library.hop_codes[index].tolist())
            self._made[index] = event
        return event

    def _annotate_made(self) -> None:
        codes = self.library.hop_codes
        for index, event in self._made.items():
            event.hop_state_codes = tuple(codes[index].tolist())
