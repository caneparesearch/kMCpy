"""Reading NEB endpoints onto the local sites of a cluster space.

``match_neb_entry(space, entry)`` places both endpoints of an ``NEBEntry`` on
the lattice of a ``LocalClusterSpace`` and reads the occupation of its local
sites, with the direction of the hop relative to the space's.
"""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure

from kmcpy.structure.alignment import CellAlignment
from kmcpy.structure.species import species_label

# Largest distance (Angstrom) between a local-environment site and the atom read
# onto it from an NEB endpoint; relaxed endpoints move atoms by a few tenths.
NEB_SITE_TOLERANCE = 1.0
# Largest distance (Angstrom) between a local site and the atom read onto it
# once an NEB endpoint has been placed on the lattice (atoms are then exactly
# on their sites).
IDEAL_SITE_TOLERANCE = 0.1
# Largest difference (Angstrom) between an NEB hop (the moving atom's path)
# and the model's hop vector.
NEB_HOP_TOLERANCE = 0.5


def match_neb_entry(space, entry) -> tuple[np.ndarray, int]:
    """Return the local occupation of an NEB entry and its direction.

    Both endpoints are first placed on the lattice (``CellAlignment``):
    the atoms on fixed sites are matched to the model's unit cell, so the
    NEB cell may be any supercell, turned, strained and shifted, and
    every atom is moved to its lattice site. Relaxation therefore cannot
    make an atom look like a vacancy; an atom that is not on any site
    (more than 1 Angstrom off, or between two sites) raises.

    The environment is then centered on the end of the hop that fits it
    (for a Na1-centered model, the Na1 end), read from the endpoint in
    which the hopping atom sits there. ``direction`` is +1 if the entry
    hops away from that end (the model's orientation) and -1 if it hops
    towards it.

    For a hop-centered space, the environment is placed on the midpoint
    of the hopping atom's path, turned by a crystal rotation that maps
    the model's hop onto the path (``direction`` +1) or onto the
    reversed path (-1).
    """
    initial, final = ideal_endpoints(space, entry)
    moving = entry.moving_site
    if space.hop_vector is not None:
        return _match_hop_entry(space, initial, final, moving, entry.name)
    problems = []
    for structure, direction in ((initial, 1), (final, -1)):
        try:
            return local_states(space, structure, structure[moving].coords, IDEAL_SITE_TOLERANCE), direction
        except ValueError as error:
            problems.append(str(error))
    raise ValueError(
        f"NEB entry {entry.name!r} does not fit the local environment at either "
        f"end of its hop (initial end: {problems[0]}; final end: {problems[1]}). "
        "Check that it is the same kind of hop as the model's."
    )


def local_states(space, structure: Structure, center, tol: float = NEB_SITE_TOLERANCE) -> np.ndarray:
    """Read the occupation of every local site from a structure.

    The local environment is placed at ``center`` (Cartesian, Angstrom) of
    ``structure``, which can be any cell (e.g. a relaxed NEB supercell) in
    the orientation of the lattice the model was built on. Each local site
    takes the species of the atom within ``tol`` of it, or the vacancy
    state if there is none. Environments of symmetry-equivalent sites are
    read through the crystal's symmetry rotations (identity first); a
    rotation is used only if the fixed atoms near the environment are
    found at their rotated positions too, so an empty position is not
    mistaken for a vacancy because of a wrong rotation or center. Raises
    ``ValueError`` if the structure does not fit the environment there.
    """
    if space.local_allowed_species is None or space.local_env_structure is None:
        raise ValueError(
            "This model does not record the allowed species of its local "
            "sites (built with an older kMCpy). Rebuild it with "
            "LCEBarrierModel.build(...) to fit NEB entries."
        )
    rotations = space.symmetry_rotations or [np.eye(3).tolist()]
    error = None
    for rotation in rotations:
        try:
            return _read_local_states(space, 
                structure, np.asarray(center, dtype=float), np.asarray(rotation), tol
            )
        except ValueError as problem:
            error = error or problem
    raise error


def ideal_endpoints(space, entry) -> tuple[Structure, Structure]:
    """The endpoints of an NEB entry with every atom on its lattice site.

    One alignment, found from the initial endpoint, places both, so the
    two keep their atom order and their relation (see ``match_neb_entry``).
    """
    if space.unit_cell is None:
        raise ValueError(
            "This model does not store the unit cell of its lattice (built before "
            "kMCpy 0.5), which reading NEB entries needs. Rebuild it with "
            "LCEBarrierModel.build(...)."
        )
    try:
        alignment = CellAlignment.find(space.unit_cell, entry.initial)
        return alignment.ideal_structure(entry.initial), alignment.ideal_structure(entry.final)
    except ValueError as error:
        raise ValueError(f"NEB entry {entry.name!r}: {error}") from error


def neb_correlations(space, entries) -> np.ndarray:
    """Correlation matrix of NEB entries, one row per entry."""
    return np.array([space.correlations(match_neb_entry(space, entry)[0]) for entry in entries])


def _read_local_states(space, structure, center, rotation, tol) -> np.ndarray:
    """Local states read with the environment turned by ``rotation`` about ``center``."""
    fixed_offsets = np.asarray(space.fixed_offsets or [], dtype=float).reshape(-1, 3)
    for species, offset in zip(space.fixed_species or [], fixed_offsets @ rotation.T):
        nearby = structure.get_sites_in_sphere(center + offset, tol)
        found = species_label(min(nearby, key=lambda site: site.nn_distance).specie) if nearby else None
        if found != species:
            raise ValueError(
                f"no {species} atom within {tol} Angstrom of the fixed {species} at "
                f"{np.round(offset, 2).tolist()} from the center"
                + (f" (found {found})" if found else "")
            )
    offsets = np.asarray(space.local_env_structure.cart_coords, dtype=float) @ rotation.T
    values = []
    for index, (offset, allowed) in enumerate(zip(offsets, space.local_allowed_species)):
        nearby = structure.get_sites_in_sphere(center + offset, tol)
        if nearby:
            label = species_label(min(nearby, key=lambda site: site.nn_distance).specie)
        elif "X" in allowed:
            label = "X"
        else:
            raise ValueError(
                f"no atom within {tol} Angstrom of local site {index} "
                f"({'/'.join(allowed)})"
            )
        if label not in allowed:
            raise ValueError(
                f"{label} found on local site {index}, which allows {'/'.join(allowed)}"
            )
        values.append(space.basis.state_value(allowed.index(label), len(allowed)))
    return np.array(values)


def _match_hop_entry(space, initial, final, moving, name) -> tuple[np.ndarray, int]:
    """``match_neb_entry`` for a hop-centered space, on ideal endpoints."""
    start = initial[moving].coords
    delta = final[moving].frac_coords - initial[moving].frac_coords
    delta -= np.round(delta)
    path = initial.lattice.get_cartesian_coords(delta)
    midpoint = start + path / 2
    hop_vector = np.asarray(space.hop_vector, dtype=float)
    rotations = [np.asarray(rotation) for rotation in space.symmetry_rotations or [np.eye(3).tolist()]]
    problems = []
    for direction in (1, -1):
        for rotation in rotations:
            if np.linalg.norm(rotation @ hop_vector - direction * path) > NEB_HOP_TOLERANCE:
                continue
            for structure in (initial, final):
                try:
                    return _read_local_states(space, structure, midpoint, rotation, IDEAL_SITE_TOLERANCE), direction
                except ValueError as error:
                    problems.append(str(error))
    if not problems:
        raise ValueError(
            f"NEB entry {name!r}: its hop ({np.linalg.norm(path):.2f} Angstrom) is not "
            f"a {'-'.join(space.hop)} hop ({np.linalg.norm(hop_vector):.2f} Angstrom) in any "
            "symmetric orientation."
        )
    raise ValueError(
        f"NEB entry {name!r} does not fit the {'-'.join(space.hop)} hop environment "
        f"({problems[0]}). Check that it is the same kind of hop as the model's."
    )
