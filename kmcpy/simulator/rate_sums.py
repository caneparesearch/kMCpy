"""Sums of event rates, for picking the next event in proportion to its rate.

``RateSums`` keeps the sums either in a tree of partial sums (``"tree"``,
the default) or as a running total (``"sequential"``, which reproduces seeded
runs of kMCpy 0.3). The numba kernels below are shared by the Python steps in
``KMC`` and the compiled steps in ``compiled_steps``, so both pick the same
events.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

RATE_SUM_MODES = ("tree", "sequential")


@nb.njit(cache=True)
def cumulative_sum_from(values, cumulative, start):
    """Recompute ``cumulative = np.cumsum(values)`` from index ``start`` on.

    Entries before ``start`` are unchanged when only ``values[start:]``
    changed. The sums are added in the same order as ``np.cumsum``, so the
    result is identical to recomputing all of it.
    """
    total = cumulative[start - 1] if start > 0 else 0.0
    for index in range(start, len(values)):
        total += values[index]
        cumulative[index] = total


@nb.njit(cache=True)
def build_rate_tree(rates):
    """Return a binary tree of partial sums of ``rates``.

    Leaves ``tree[size + i]`` hold the rates (``size`` is the smallest power
    of two not below ``len(rates)``, extra leaves are 0), every node holds
    the sum of its two children, and ``tree[1]`` is the total. A changed rate
    then updates one path to the root instead of all later cumulative sums.
    """
    size = 1
    while size < len(rates):
        size *= 2
    tree = np.zeros(2 * size, dtype=np.float64)
    for index in range(len(rates)):
        tree[size + index] = rates[index]
    for node in range(size - 1, 0, -1):
        tree[node] = tree[2 * node] + tree[2 * node + 1]
    return tree


@nb.njit(cache=True)
def update_rate_tree(tree, rates, indices, nodes):
    """Copy ``rates[indices]`` into the leaves of ``tree`` and recompute their ancestors.

    Each node is recomputed from its children, so the tree depends only on
    the current rates, not on the order of earlier updates. Leaves whose
    rate did not change are skipped, and the ancestors are recomputed one
    level at a time. For ascending ``indices`` (as dependencies are) a node
    shared by several changed leaves is recomputed once; otherwise it may be
    recomputed again, with the same result. ``nodes`` is an ``int64`` work
    array at least as long as ``indices``.
    """
    size = len(tree) // 2
    count = 0
    for index in indices:
        leaf = size + index
        if tree[leaf] != rates[index]:
            tree[leaf] = rates[index]
            nodes[count] = leaf // 2
            count += 1
    # All leaves are at the same depth, so every node in nodes[:count] is too.
    while count > 0 and nodes[0] >= 1:
        unique = 0
        previous = -1
        for position in range(count):
            node = nodes[position]
            if node != previous:
                tree[node] = tree[2 * node] + tree[2 * node + 1]
                nodes[unique] = node // 2
                unique += 1
                previous = node
        count = unique


@nb.njit(cache=True)
def select_from_rate_tree(tree, target):
    """Index of the event whose share of the summed rates contains ``target``.

    Walks down from the root, never into a subtree whose rates are all zero,
    so an event with zero rate is never picked even when rounding puts
    ``target`` on a boundary.
    """
    size = len(tree) // 2
    node = 1
    while node < size:
        left = tree[2 * node]
        if tree[2 * node + 1] == 0.0 or (target < left and left > 0.0):
            node = 2 * node
        else:
            target -= left
            node = 2 * node + 1
    return node - size


class RateSums:
    """Sums of the event rates in one of ``RATE_SUM_MODES``.

    Exactly one of ``tree`` and ``cumulative`` is used; the other is an
    empty array, so compiled code can tell the modes apart by length.
    """

    def __init__(self, rates: np.ndarray, mode: str = "tree") -> None:
        if mode not in RATE_SUM_MODES:
            raise ValueError(f"rate_sum must be one of {list(RATE_SUM_MODES)}, not {mode!r}")
        self.mode = mode
        empty = np.zeros(0, dtype=np.float64)
        rates = np.asarray(rates, dtype=np.float64)
        self.tree = build_rate_tree(rates) if mode == "tree" else empty
        self.cumulative = np.cumsum(rates) if mode == "sequential" else empty

    @property
    def total(self) -> float:
        """Sum of all rates in Hz."""
        if self.mode == "tree":
            return float(self.tree[1])
        return float(self.cumulative[-1]) if len(self.cumulative) else 0.0

    def update(self, rates: np.ndarray, indices: np.ndarray) -> None:
        """Take the new ``rates[indices]`` into the sums (``indices``: int64 array)."""
        if len(indices) == 0:
            return
        if self.mode == "tree":
            update_rate_tree(self.tree, rates, indices, np.empty(len(indices), dtype=np.int64))
        else:
            cumulative_sum_from(rates, self.cumulative, indices.min())

    def pick(self, rng: np.random.Generator) -> tuple[int, float]:
        """Draw the next event index and waiting time in s.

        Uses two numbers from ``rng``, like the compiled steps. The first
        picks the event: the tree compares it scaled to the total rate, and
        ``sequential`` compares it with the sums divided by the total (as
        kMCpy 0.3 did). ``rng.random()`` is below 1, so the pick lands on an
        event with a nonzero rate.
        """
        draw = rng.random()
        draw_time = rng.random()
        total = self.total
        if not total > 0:
            raise RuntimeError(f"No event can happen: the total rate is {total} Hz")
        if self.mode == "tree":
            index = select_from_rate_tree(self.tree, draw * total)
        else:
            # Normalized sums, as in kMCpy 0.3, so seeded 0.3 runs pick the
            # same events.
            index = np.searchsorted(self.cumulative / total, draw, side="right")
        # math.log is the C library log that the compiled steps use as well.
        return int(index), float((-1.0 / total) * math.log(draw_time))
