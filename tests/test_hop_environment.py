"""Hop-centered local environments (LocalLatticeStructure.from_hop / sites_of)."""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.structure import LocalLatticeStructure
from kmcpy.structure.local_lattice_structure import symmetry_rotations

CIF = Path(__file__).parent / "files" / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"


@pytest.fixture(scope="module")
def lattice():
    return kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)


@pytest.fixture(scope="module")
def local(lattice):
    return LocalLatticeStructure.from_hop(lattice, ("Na1", "Na2"), cutoff=4.0)


def _hop_geometry(structure, sites, start, end):
    """Distances among the hop's environment sites and its two ends (nearest images)."""
    origin = structure[start]
    points = []
    for index in [*sites, end]:
        _, image = origin.distance_and_image(structure[index])
        points.append(structure.lattice.get_cartesian_coords(structure[index].frac_coords + image))
    points = np.array(points + [origin.coords])
    points = np.vstack([points[:-2], points[-1:], points[-2:-1]])  # sites, start, end
    return np.linalg.norm(points[:, None] - points[None], axis=-1)


@pytest.mark.unit
def test_hop_environment_holds_the_sites_near_either_end(local):
    assert local.hop == ("Na1", "Na2") and local.cutoff == 4.0
    half = np.asarray(local.hop_vector) / 2
    assert np.linalg.norm(local.hop_vector) == pytest.approx(3.478, abs=1e-3)
    assert len(local.structure) == 14
    assert sorted({site.species_string for site in local.structure}) == ["Na", "Si"]
    for offset in local.structure.cart_coords:
        to_ends = (np.linalg.norm(offset + half), np.linalg.norm(offset - half))
        assert min(to_ends) <= 4.0 and min(to_ends) > 1e-3
    assert len(local.symmetry_rotations) == 12
    assert local.local_environment_hash


@pytest.mark.unit
def test_every_hop_is_listed_in_the_reference_order(lattice, local):
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    active = supercell.active_site_order.active_structure()
    events = kmcpy.HopEvents(cutoff=4.0, site="Na1").generate(supercell)
    reference = local.hop_cluster().distance_matrix
    by_start = {}
    for event in events.events:
        start, end = event.mobile_ion_indices
        sites = local.sites_of(active, start, end)
        np.testing.assert_allclose(_hop_geometry(active, sites, start, end), reference, atol=1e-8)
        by_start.setdefault(start, set()).add(tuple(sites))
    # Each hop from a site has its own environment (a site-centered one is shared).
    assert all(len(lists) == 6 for lists in by_start.values())


@pytest.mark.unit
def test_translated_reference_hop_gives_the_reference_positions(lattice, local):
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    active = supercell.active_site_order.active_structure()
    events = kmcpy.HopEvents(cutoff=4.0, site="Na1").generate(supercell)
    reference = np.asarray(local.structure.cart_coords)
    hop_vector = np.asarray(local.hop_vector)
    matches = 0
    for event in events.events:
        start, end = event.mobile_ion_indices
        _, image = active[start].distance_and_image(active[end])
        end_coords = active.lattice.get_cartesian_coords(active[end].frac_coords + image)
        if not np.allclose(end_coords - active[start].coords, hop_vector, atol=1e-6):
            continue  # not a translation of the reference hop
        midpoint = (active[start].coords + end_coords) / 2
        offsets = []
        for index in local.sites_of(active, start, end):
            _, image = active[start].distance_and_image(active[index])
            offsets.append(active.lattice.get_cartesian_coords(active[index].frac_coords + image) - midpoint)
        np.testing.assert_allclose(offsets, reference, atol=1e-6)
        matches += 1
    assert matches > 0


@pytest.mark.unit
def test_too_small_cell_is_rejected(lattice):
    wide = LocalLatticeStructure.from_hop(lattice, ("Na1", "Na2"), cutoff=6.0)
    active = lattice.active_site_order.active_structure()
    start = next(i for i, site in enumerate(active) if site.properties.get("label") == "Na1")
    end = min(
        (i for i, site in enumerate(active) if site.properties.get("label") == "Na2"),
        key=lambda i: active.get_distance(start, i),
    )
    with pytest.raises(ValueError, match="too small"):
        wide.sites_of(active, start, end)


@pytest.mark.unit
def test_symmetry_comes_from_the_full_crystal():
    # The Li sites alone are simple cubic; the fixed O breaks the cubic symmetry.
    lattice = Lattice.cubic(4.0)
    li_only = Structure(lattice, ["Li"], [[0, 0, 0]])
    with_o = Structure(lattice, ["Li", "O"], [[0, 0, 0], [0.5, 0.2, 0.0]])
    assert len(symmetry_rotations(with_o)) < len(symmetry_rotations(li_only))
