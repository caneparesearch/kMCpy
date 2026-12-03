"""Numba kernels for local cluster expansion correlations and composite rates.

Cluster indices are passed as flat CSR-style arrays built by
``flatten_cluster_indices``; the nested lists stay in Python.
``LCEKernelInputs`` bundles one model's arrays for the batched composite
rate kernel.

A correlation is a sum over the clusters of an orbit of the product of the
sites' basis values. The rate kernel takes each event's site values once
(``gather_site_values``) and multiplies those. When every local site has two
species, the values are -1 (state 0) and +1 (state 1), so a cluster's product
is -1 exactly when an odd number of its sites is in state 0: the kernel then
counts those with one bit mask per cluster (``parity_correlation``). Both
give the same floating-point values as ``decorated_correlation``, the
reference used by the Python path.
"""

from __future__ import annotations

from typing import NamedTuple

import math

import numba as nb
import numpy as np

from kmcpy.event.periodic import fill_periodic_sites


class LCEKernelInputs(NamedTuple):
    """Arrays describing one ``LocalClusterExpansion`` for the rate kernel.

    ``cluster_masks`` has one bit mask of local sites per cluster when every
    site has the binary values -1/+1 (at most 64 sites), else it is empty.
    """

    correlation_count: int
    orbit_offsets: np.ndarray
    cluster_offsets: np.ndarray
    sites: np.ndarray
    basis: np.ndarray
    site_basis_values: np.ndarray
    cluster_masks: np.ndarray
    keci: np.ndarray
    empty_cluster: float

    @classmethod
    def empty(cls) -> "LCEKernelInputs":
        """Placeholder inputs for an absent submodel (evaluates to zero terms)."""
        return cls(
            0,
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            EMPTY_SITE_BASIS_VALUES,
            NO_CLUSTER_MASKS,
            np.zeros(0, dtype=np.float64),
            0.0,
        )


# Placeholders for an absent submodel / a model without binary bit masks.
EMPTY_SITE_BASIS_VALUES = np.zeros((1, 1, 1), dtype=np.float64)
NO_CLUSTER_MASKS = np.zeros(0, dtype=np.uint64)


def binary_cluster_masks(cluster_offsets, sites, basis, site_basis_values) -> np.ndarray:
    """One bit mask of local sites per cluster, if every site has the values -1, +1.

    Returns ``NO_CLUSTER_MASKS`` when a site has more than two species, the
    values are not exactly -1 (state 0) and +1 (state 1), a site function
    other than the first is used, or there are more than 64 local sites.
    """
    values = np.asarray(site_basis_values, dtype=np.float64)
    if (
        values.ndim != 3
        or values.shape[0] > 64
        or values.shape[1] != 2
        or values.shape[2] != 1
        or not np.all(values[:, 0, 0] == -1.0)
        or not np.all(values[:, 1, 0] == 1.0)
        or np.any(np.asarray(basis) != 0)
    ):
        return NO_CLUSTER_MASKS
    cluster_offsets = np.asarray(cluster_offsets, dtype=np.int64)
    bits = np.left_shift(np.uint64(1), np.asarray(sites, dtype=np.uint64))
    masks = np.zeros(len(cluster_offsets) - 1, dtype=np.uint64)
    for cluster in range(len(masks)):
        for bit in bits[cluster_offsets[cluster]:cluster_offsets[cluster + 1]]:
            masks[cluster] |= bit
    return masks


def nested_indices(nested) -> list[list[list[int]]]:
    """``[feature][cluster][index]`` integers as nested lists of ``int``.

    The form stored in ``LocalClusterSpace.cluster_site_indices`` and
    ``correlation_basis_indices``.
    """
    return [[[int(index) for index in cluster] for cluster in group] for group in nested]


def flatten_cluster_indices(cluster_site_indices, cluster_basis_indices=None):
    """Flatten nested ``[orbit][cluster][site]`` indices into CSR-style arrays.

    Returns ``(orbit_offsets, cluster_offsets, sites, basis)``. Clusters of
    orbit ``i`` are ``orbit_offsets[i]:orbit_offsets[i + 1]`` and sites of
    cluster ``j`` are ``sites[cluster_offsets[j]:cluster_offsets[j + 1]]``.
    ``basis`` is aligned with ``sites`` (all zeros when no basis indices are
    given).
    """
    orbit_offsets = [0]
    cluster_offsets = [0]
    sites = []
    basis = []
    for orbit_index, orbit in enumerate(cluster_site_indices):
        basis_orbit = (
            cluster_basis_indices[orbit_index]
            if cluster_basis_indices is not None
            else None
        )
        for cluster_index, cluster in enumerate(orbit):
            basis_cluster = (
                basis_orbit[cluster_index] if basis_orbit is not None else None
            )
            for site_position, site_index in enumerate(cluster):
                sites.append(int(site_index))
                basis.append(
                    int(basis_cluster[site_position])
                    if basis_cluster is not None
                    else 0
                )
            cluster_offsets.append(len(sites))
        orbit_offsets.append(len(cluster_offsets) - 1)
    return (
        np.asarray(orbit_offsets, dtype=np.int64),
        np.asarray(cluster_offsets, dtype=np.int64),
        np.asarray(sites, dtype=np.int64),
        np.asarray(basis, dtype=np.int64),
    )


@nb.njit(cache=True)
def decorated_correlation(
    corr,
    occ_latt,
    orbit_offsets,
    cluster_offsets,
    sites,
    basis,
    site_basis_values,
):
    """
    Calculate decorated multicomponent correlation functions.

    ``occ_latt`` stores species-state indices. ``site_basis_values`` maps
    ``[local_site, state_index, basis_index]`` to the scalar basis value.
    """
    for i in range(len(orbit_offsets) - 1):
        corr[i] = 0.0
        for cluster in range(orbit_offsets[i], orbit_offsets[i + 1]):
            corr_cluster = 1.0
            for position in range(cluster_offsets[cluster], cluster_offsets[cluster + 1]):
                occ_site = sites[position]
                state_index = int(occ_latt[occ_site])
                basis_index = int(basis[position])
                corr_cluster *= site_basis_values[occ_site, state_index, basis_index]
            corr[i] += corr_cluster


@nb.njit(cache=True)
def gathered_correlation(corr, site_values, orbit_offsets, cluster_offsets, sites, basis):
    """``decorated_correlation`` from the site values ``site_values[site, basis_index]`` of one occupation."""
    for i in range(len(orbit_offsets) - 1):
        corr[i] = 0.0
        for cluster in range(orbit_offsets[i], orbit_offsets[i + 1]):
            corr_cluster = 1.0
            for position in range(cluster_offsets[cluster], cluster_offsets[cluster + 1]):
                corr_cluster *= site_values[sites[position], basis[position]]
            corr[i] += corr_cluster


@nb.njit(inline="always")
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@nb.njit(cache=True)
def parity_correlation(corr, state_zero_mask, orbit_offsets, cluster_masks):
    """Binary-site correlations: each cluster gives -1 if an odd number of its sites is in state 0, else +1.

    ``state_zero_mask`` has bit ``k`` set when local site ``k`` is in state 0.
    The sums are small integers, so they equal the floating-point sums of
    ``decorated_correlation`` exactly.
    """
    for i in range(len(orbit_offsets) - 1):
        odd = 0
        for cluster in range(orbit_offsets[i], orbit_offsets[i + 1]):
            odd += _popcount(cluster_masks[cluster] & state_zero_mask) & np.uint64(1)
        corr[i] = float(orbit_offsets[i + 1] - orbit_offsets[i]) - 2.0 * float(odd)


@nb.njit(cache=True)
def event_correlation(
    corr,
    site_values,
    occupations,
    env_sites,
    start,
    stop,
    orbit_offsets,
    cluster_offsets,
    sites,
    basis,
    site_basis_values,
    cluster_masks,
):
    """Fill ``corr`` for the environment ``env_sites[start:stop]`` of one event.

    ``site_values`` is a work array of shape ``site_basis_values.shape[::2]``.
    """
    n_local = min(stop - start, site_basis_values.shape[0])
    if len(cluster_masks) > 0:
        state_zero_mask = np.uint64(0)
        for offset in range(n_local):
            if occupations[env_sites[start + offset]] == 0:
                state_zero_mask |= np.uint64(1) << np.uint64(offset)
        parity_correlation(corr, state_zero_mask, orbit_offsets, cluster_masks)
    else:
        for offset in range(n_local):
            state = occupations[env_sites[start + offset]]
            for b in range(site_basis_values.shape[2]):
                site_values[offset, b] = site_basis_values[offset, state, b]
        gathered_correlation(corr, site_values, orbit_offsets, cluster_offsets, sites, basis)


@nb.njit(cache=True)
def arrhenius_rate(attempt_frequency, e_barrier, k_times_temperature):
    """Rate in Hz for a barrier in meV, ``nu * exp(-E / kT)``; ``inf`` on overflow.

    The batched kernel and ``BarrierModel.compute_rates`` both call this
    compiled function, so a rate rounds the same way on every CPU
    whichever path computes it.
    """
    return attempt_frequency * math.exp(-e_barrier / k_times_temperature)


@nb.njit(cache=True)
def lce_barrier_rates(
    rates,
    event_indices,
    occupations,
    from_sites,
    to_sites,
    hop_codes,
    env_offsets,
    env_sites,
    template_unit_bases,
    template_offset_index,
    neighbor_cells,
    env_buffer,
    kra_correlation_count,
    kra_orbit_offsets,
    kra_cluster_offsets,
    kra_sites,
    kra_basis,
    kra_site_basis_values,
    kra_cluster_masks,
    kra_keci,
    kra_empty_cluster,
    has_delta_e_model,
    shared_correlations,
    site_correlation_count,
    site_orbit_offsets,
    site_cluster_offsets,
    site_sites,
    site_basis,
    site_site_basis_values,
    site_cluster_masks,
    site_keci,
    site_empty_cluster,
    attempt_frequency,
    k_times_temperature,
    rate_table,
    code_min,
    code_base,
):
    """Rates of ``LCEBarrierModel`` for many events, in compiled code.

    The arithmetic gives the same values as the Python path (``predict`` of
    both parts, then ``BarrierModel.compute_rates``), so both give identical
    rates. With ``shared_correlations`` the two parts have the same cluster
    space and one correlation vector serves both.

    A rate depends only on the occupations of the event's environment sites
    and the hop direction. When ``rate_table`` has rows, each rate is stored
    in ``rate_table[code, 0 or 1]`` (NaN until first computed), where
    ``code`` reads the environment occupations as digits in base
    ``code_base`` after subtracting ``code_min``. Every event must then have
    the same environment length and ``code_base ** length`` rows.

    The environment sites are ``env_sites[env_offsets[e]:env_offsets[e + 1]]``,
    or, when ``template_unit_bases`` has rows, columns ``2..`` of the event's
    ``PeriodicEventLayout`` template (see ``kmcpy.event.periodic``), read in
    place for the table and written to ``env_buffer`` (the dtype of
    ``env_sites``) for the correlations.
    """
    use_table = rate_table.shape[0] > 0
    n_templates = template_unit_bases.shape[0]
    periodic = n_templates > 0
    kra_corr = np.empty(kra_correlation_count)
    kra_values = np.empty((kra_site_basis_values.shape[0], kra_site_basis_values.shape[2]))
    site_corr = kra_corr if shared_correlations else np.empty(site_correlation_count)
    site_values = np.empty((site_site_basis_values.shape[0], site_site_basis_values.shape[2]))
    for position in range(len(event_indices)):
        event_index = event_indices[position]
        from_occ = occupations[from_sites[event_index]]
        to_occ = occupations[to_sites[event_index]]
        if from_occ == hop_codes[event_index, 0] and to_occ == hop_codes[event_index, 1]:
            direction = 1
        elif from_occ == hop_codes[event_index, 2] and to_occ == hop_codes[event_index, 3]:
            direction = -1
        else:
            rates[position] = 0.0
            continue

        if periodic:
            cell = event_index // n_templates
            template = event_index - cell * n_templates
            start = 2
            stop = template_unit_bases.shape[1]
        else:
            cell = 0
            template = 0
            start = env_offsets[event_index]
            stop = env_offsets[event_index + 1]
        code = 0
        column = 0 if direction == 1 else 1
        in_table = use_table
        if use_table:
            for offset in range(start, stop):
                if periodic:
                    site = template_unit_bases[template, offset] + neighbor_cells[cell, template_offset_index[template, offset]]
                else:
                    site = env_sites[offset]
                digit = occupations[site] - code_min
                if digit < 0 or digit >= code_base:
                    in_table = False  # outside the range the table was sized for
                    break
                code = code * code_base + digit
            if in_table and code < rate_table.shape[0]:
                stored = rate_table[code, column]
                if stored == stored:  # not NaN: computed before
                    rates[position] = stored
                    continue
            else:
                in_table = False

        if periodic:
            env = env_buffer
            env_start = 0
            env_stop = fill_periodic_sites(
                env_buffer, event_index, 2, template_unit_bases, template_offset_index, neighbor_cells
            )
        else:
            env = env_sites
            env_start = start
            env_stop = stop
        event_correlation(
            kra_corr, kra_values, occupations, env, env_start, env_stop,
            kra_orbit_offsets, kra_cluster_offsets, kra_sites, kra_basis,
            kra_site_basis_values, kra_cluster_masks,
        )
        e_kra = np.dot(kra_corr, kra_keci) + kra_empty_cluster
        delta_e_site = 0.0
        if has_delta_e_model:
            if not shared_correlations:
                event_correlation(
                    site_corr, site_values, occupations, env, env_start, env_stop,
                    site_orbit_offsets, site_cluster_offsets, site_sites, site_basis,
                    site_site_basis_values, site_cluster_masks,
                )
            delta_e_site = direction * (np.dot(site_corr, site_keci) + site_empty_cluster)
        e_barrier = e_kra + delta_e_site / 2
        rate = arrhenius_rate(attempt_frequency, e_barrier, k_times_temperature)
        rates[position] = rate
        if in_table:
            rate_table[code, column] = rate
