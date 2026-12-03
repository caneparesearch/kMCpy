"""Events stored as unit-cell templates translated to every cell (internal).

The events of ``HopEvents`` are lattice translations of the events of one
unit cell. ``PeriodicEventLayout`` stores only those templates: event
``e = cell * n_templates + t`` is template ``t`` translated to cell ``cell``
(cells numbered in C order of the supercell shape), and its site ``k`` is
active site ``units[t, k] * n_cells + (cell shifted by offsets[t, k])``.
Columns 0 and 1 are the two end sites, the rest the local sites. The
shifted cells come from a table ``neighbor_cells[cell, d]`` over the few
distinct offsets ``d`` of the templates, so finding a site takes two reads
and no branches.

The engine and the compiled kernels read sites and dependencies through
``fill_event_sites`` and ``fill_dependents``, which compute them from the
templates, so a large supercell needs neither the local-site arrays nor the
dependency arrays. Libraries without a layout (event files, events added by
hand) store both as CSR arrays, and the same functions read those.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

# Events made at a time when the full arrays are written out.
EVENTS_PER_BLOCK = 1 << 18

EMPTY_UNITS = np.zeros((0, 0), dtype=np.int64)
EMPTY_INDEX = np.zeros(0, dtype=np.int64)
EMPTY_CELLS = np.zeros((0, 0), dtype=np.int32)


@dataclass(frozen=True, eq=False)
class PeriodicEventLayout:
    """Event templates of one unit cell and the supercell they tile (see the module docstring).

    Attributes:
        shape: Supercell shape ``(3,)``.
        units: ``(n_templates, width)`` compact unit-cell site of each site
            (its active index is ``units * n_cells + cell``).
        offsets: ``(n_templates, width, 3)`` cell of each site relative to
            the event's cell. Twice the largest offset must be below the
            shape on every axis, so a translated event never lists one site
            twice and every translation has the same geometry.
    """

    shape: np.ndarray
    units: np.ndarray
    offsets: np.ndarray

    def __post_init__(self) -> None:
        shape = np.ascontiguousarray(self.shape, dtype=np.int64).reshape(3)
        units = np.ascontiguousarray(self.units, dtype=np.int64)
        offsets = np.ascontiguousarray(self.offsets, dtype=np.int64)
        if units.ndim != 2 or units.shape[1] < 2 or offsets.shape != (*units.shape, 3):
            raise ValueError("units must be (templates, width >= 2) and offsets (templates, width, 3)")
        if np.any(2 * np.abs(offsets).max(axis=(0, 1), initial=0) >= shape):
            raise ValueError("The supercell is too small for these event templates")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "offsets", offsets)

    @classmethod
    def fits(cls, shape, offsets) -> bool:
        """Whether templates with these cell offsets can tile a supercell of ``shape``."""
        largest = np.abs(np.asarray(offsets)).reshape(-1, 3).max(axis=0, initial=0)
        return bool(np.all(2 * largest < np.asarray(shape)))

    @property
    def n_templates(self) -> int:
        return int(self.units.shape[0])

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.shape))

    @property
    def width(self) -> int:
        """Sites per event (two end sites, then the local sites)."""
        return int(self.units.shape[1])

    def __len__(self) -> int:
        return self.n_templates * self.n_cells

    def as_dict(self) -> dict:
        return {"shape": self.shape.tolist(), "units": self.units.tolist(), "offsets": self.offsets.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "PeriodicEventLayout":
        return cls(data["shape"], data["units"], data["offsets"])

    def site_source(self) -> tuple:
        """``(unit_bases, offset_index, neighbor_cells)`` for ``fill_event_sites`` (made once).

        Site ``k`` of template ``t`` in cell ``c`` is
        ``unit_bases[t, k] + neighbor_cells[c, offset_index[t, k]]``.
        """
        cached = self.__dict__.get("_site_source")
        if cached is None:
            vectors, inverse = np.unique(self.offsets.reshape(-1, 3), axis=0, return_inverse=True)
            # Unsigned: indexing with it needs no negative-index handling in compiled code.
            offset_index = np.ascontiguousarray(inverse.reshape(self.units.shape), dtype=np.uint32)
            unit_bases = np.ascontiguousarray(self.units * self.n_cells)
            cached = (unit_bases, offset_index, neighbor_cells(self.shape, vectors))
            object.__setattr__(self, "_site_source", cached)
        return cached

    def site_rows(self, first: int, stop: int, dtype=np.int64) -> np.ndarray:
        """Sites of events ``first..stop-1`` as a ``(stop - first, width)`` array."""
        rows = np.empty((stop - first, self.width), dtype=dtype)
        _site_rows(rows, first, *self.site_source())
        return rows

    def arrays(self, dtype) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(mobile_site_indices, local_offsets, local_sites)`` of every event, as an ``EventLibrary`` stores them."""
        n_events, width = len(self), self.width
        mobile = np.empty((n_events, 2), dtype=dtype)
        local = np.empty(n_events * (width - 2), dtype=dtype)
        for first in range(0, n_events, EVENTS_PER_BLOCK):
            stop = min(first + EVENTS_PER_BLOCK, n_events)
            rows = self.site_rows(first, stop, dtype)
            mobile[first:stop] = rows[:, :2]
            local[first * (width - 2):stop * (width - 2)] = rows[:, 2:].ravel()
        offsets = np.arange(n_events + 1, dtype=np.int64) * (width - 2)
        return mobile, offsets, local

    def mobile_site_indices(self, dtype) -> np.ndarray:
        """The two end sites of every event, ``(n, 2)``."""
        end_sites = PeriodicEventLayout(self.shape, self.units[:, :2], self.offsets[:, :2])
        mobile = np.empty((len(self), 2), dtype=dtype)
        _site_rows(mobile, 0, *end_sites.site_source())
        return mobile

    def dependency_source(self, local_sites: bool = True) -> tuple:
        """``(template_offsets, templates, delta_index, neighbor_cells)`` for ``fill_dependents``.

        Event ``j`` depends on event ``i`` when one of the sites ``j``'s rate
        uses (its end sites, and its local sites with ``local_sites``) is an
        end site of ``i``. For template ``t`` this lists every template
        ``t'`` and cell shift that does: end site ``k`` of ``t`` (unit ``u``,
        offset ``o``) is site ``k'`` of ``t'`` (same unit, offset ``o'``)
        translated by ``o - o'``. Entries are sorted by the shift (C order)
        and template, so for most cells the dependent events come out
        sorted; the shifted cells come from a ``neighbor_cells`` table.
        """
        used = self.width if local_sites else 2
        units, offsets = self.units, self.offsets
        rows: list[list[tuple]] = []
        for template in range(self.n_templates):
            found = set()
            for end in range(2):
                unit, offset = units[template, end], offsets[template, end]
                matches = np.argwhere(units[:, :used] == unit)
                for other, column in matches:
                    delta = offset - offsets[other, column]
                    found.add((int(other), int(delta[0]), int(delta[1]), int(delta[2])))
            ny, nz = int(self.shape[1]), int(self.shape[2])
            rows.append(sorted(found, key=lambda entry: ((entry[1] * ny + entry[2]) * nz + entry[3], entry[0])))
        template_offsets = np.zeros(self.n_templates + 1, dtype=np.int64)
        template_offsets[1:] = np.cumsum([len(row) for row in rows])
        entries = [entry for row in rows for entry in row]
        templates = np.asarray([entry[0] for entry in entries], dtype=np.int64)
        deltas = np.asarray([entry[1:] for entry in entries], dtype=np.int64).reshape(-1, 3)
        vectors, delta_index = np.unique(deltas, axis=0, return_inverse=True)
        delta_index = delta_index.ravel().astype(np.uint32)  # unsigned, as offset_index in site_source
        return template_offsets, templates, delta_index, neighbor_cells(self.shape, vectors)


def neighbor_cells(shape, vectors) -> np.ndarray:
    """``(n_cells, len(vectors))`` table: the cell (C order in ``shape``) reached from each cell by each vector."""
    shape = np.asarray(shape, dtype=np.int64)
    n_cells = int(np.prod(shape))
    dtype = np.int32 if n_cells <= np.iinfo(np.int32).max else np.int64
    coordinates = np.indices(tuple(shape), dtype=np.int64).reshape(3, -1)
    table = np.empty((n_cells, len(vectors)), dtype=dtype)
    for column, vector in enumerate(np.asarray(vectors, dtype=np.int64).reshape(-1, 3)):
        moved = np.mod(coordinates + vector[:, None], shape[:, None])
        table[:, column] = np.ravel_multi_index(tuple(moved), tuple(shape))
    return table


@nb.njit(cache=True)
def _site_rows(rows, first, unit_bases, offset_index, neighbor_cells):
    for row in range(rows.shape[0]):
        fill_periodic_sites(rows[row], first + row, 0, unit_bases, offset_index, neighbor_cells)


@nb.njit(inline="always")
def fill_periodic_sites(buffer, event, first_column, unit_bases, offset_index, neighbor_cells):
    """Write sites ``first_column..`` of ``event`` of a ``PeriodicEventLayout`` to ``buffer``; return their count."""
    n_templates, width = unit_bases.shape
    cell = event // n_templates
    template = event - cell * n_templates
    # Rows as 1-D views: indexing them by a loop counter needs no negative-index handling.
    bases = unit_bases[template]
    offsets = offset_index[template]
    neighbors = neighbor_cells[cell]
    for column in range(first_column, width):
        buffer[column - first_column] = bases[column] + neighbors[offsets[column]]
    return width - first_column


@nb.njit(inline="always")
def fill_event_sites(buffer, event, local_offsets, local_sites, unit_bases, offset_index, neighbor_cells):
    """Write the local sites of ``event`` to ``buffer``; return their count.

    Reads ``PeriodicEventLayout.site_source()`` arrays when ``unit_bases``
    has rows, else the CSR arrays
    ``local_sites[local_offsets[event]:local_offsets[event + 1]]``.
    """
    if unit_bases.shape[0] > 0:
        return fill_periodic_sites(buffer, event, 2, unit_bases, offset_index, neighbor_cells)
    start = local_offsets[event]
    count = local_offsets[event + 1] - start
    for position in range(count):
        buffer[position] = local_sites[start + position]
    return count


@nb.njit(inline="always")
def fill_dependents(buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors):
    """Write the events whose rates change after ``event`` to ``buffer`` (sorted, no repeats); return their count.

    Reads ``PeriodicEventLayout.dependency_source`` arrays when
    ``template_offsets`` has entries, else the CSR rows
    ``dependencies[dependency_offsets[event]:dependency_offsets[event + 1]]``
    (which are sorted).
    """
    if len(template_offsets) == 0:
        start = dependency_offsets[event]
        count = dependency_offsets[event + 1] - start
        for position in range(count):
            buffer[position] = dependencies[start + position]
        return count
    n_templates = len(template_offsets) - 1
    cell = event // n_templates
    template = event - cell * n_templates
    count = 0
    ordered = True
    for entry in range(template_offsets[template], template_offsets[template + 1]):
        value = neighbors[cell, delta_index[entry]] * n_templates + templates[entry]
        if count > 0 and value <= buffer[count - 1]:
            ordered = False
        buffer[count] = value
        count += 1
    if ordered:
        return count
    # Shifts across the supercell boundary: insertion sort, and one entry
    # per event (shifts can land on the same cell in a small supercell).
    unique = 0
    for position in range(count):
        value = buffer[position]
        place = unique
        while place > 0 and buffer[place - 1] > value:
            place -= 1
        if place > 0 and buffer[place - 1] == value:
            continue
        for move in range(unique, place, -1):
            buffer[move] = buffer[move - 1]
        buffer[place] = value
        unique += 1
    return unique


@nb.njit(cache=True)
def dependency_csr(n_events, row_capacity, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors, index_type):
    """Every row of ``fill_dependents`` as CSR arrays ``(offsets, indices)``."""
    buffer = np.empty(row_capacity, dtype=np.int64)
    offsets = np.zeros(n_events + 1, dtype=np.int64)
    for event in range(n_events):
        offsets[event + 1] = offsets[event] + fill_dependents(
            buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors
        )
    indices = np.empty(offsets[n_events], dtype=index_type.dtype)
    for event in range(n_events):
        count = fill_dependents(buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors)
        for position in range(count):
            indices[offsets[event] + position] = buffer[position]
    return offsets, indices
