import pytest
import numpy as np
from pymatgen.core import Structure, Lattice
from kmcpy.structure.lattice_structure import LatticeStructure

@pytest.fixture
def simple_lattice_model():
    """A fixture to create a simple LatticeStructure for testing."""
    lattice = Lattice.cubic(3.0)
    template_structure = Structure(
        lattice,
        ["Na", "Na"],
        [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    site_mapping = {"Na": ["Na", "X"]}  # X represents a vacancy
    return LatticeStructure(template_structure=template_structure, site_mapping=site_mapping)

@pytest.fixture
def complex_lattice_model():
    """A fixture to create a more complex LatticeStructure for testing."""
    lattice = Lattice.cubic(5.0)
    template_structure = Structure(
        lattice,
        ["Na", "O", "Na", "Cl", "Cl"], 
        [[0, 0, 0], [0.25, 0, 0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.5]]
    )
    site_mapping = {
        "Na": ["Na", "X"], 
        "O": ["O", "X"], 
        "Cl": ["Cl", "X"]
    }  # X represents a vacancy
    return LatticeStructure(template_structure=template_structure, site_mapping=site_mapping)

def test_get_occ_from_structure_perfect_match(simple_lattice_model):
    """Test get_occ_from_structure with perfect match (no vacancies)."""
    model = simple_lattice_model
    structure = model.template_structure.copy()
    occ = model.get_occ_from_structure(structure)
    expected_occ = [0] * 2
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_with_vacancy(simple_lattice_model):
    """Test get_occ_from_structure with a vacancy."""
    model = simple_lattice_model
    structure = model.template_structure.copy()
    structure.remove_sites([0])  # Remove one Na to create a vacancy
    occ = model.get_occ_from_structure(structure)
    # Site 0 is now vacant (removed), site 1 is still occupied
    expected_occ = [1, 0]
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_multiple_vacancies(simple_lattice_model):
    """Test get_occ_from_structure with multiple vacancies."""
    model = simple_lattice_model
    structure = model.template_structure.copy()
    structure.remove_sites([0, 1])  # Remove both Na to create vacancies
    occ = model.get_occ_from_structure(structure)
    # Both sites should be vacant
    expected_occ = [1, 1]
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_supercell(simple_lattice_model):
    """Test get_occ_from_structure with a supercell."""
    model = simple_lattice_model
    supercell_structure = model.template_structure.copy()
    supercell_structure.make_supercell([2, 1, 1])
    occ = model.get_occ_from_structure(supercell_structure, sc_matrix=np.array([[2, 0, 0], [0, 1, 0], [0, 0, 1]]))
    # All sites should be occupied in the supercell
    expected_occ = [0] * 4
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_supercell_with_vacancies(simple_lattice_model):
    """Test get_occ_from_structure with a supercell that has vacancies."""
    model = simple_lattice_model
    supercell_structure = model.template_structure.copy()
    supercell_structure.make_supercell([2, 1, 1])
    supercell_structure.remove_sites([1, 3])  # Remove two sites to create vacancies
    occ = model.get_occ_from_structure(supercell_structure, sc_matrix=np.array([[2, 0, 0], [0, 1, 0], [0, 0, 1]]))
    # Sites 0 and 2 remain occupied, sites 1 and 3 become vacant
    expected_occ = [
        0,   # Site 0: occupied
        1,     # Site 1: vacant (removed)
        0,   # Site 2: occupied
        1      # Site 3: vacant (removed)
    ]
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_complex_structure(complex_lattice_model):
    """Test get_occ_from_structure with a more complex structure."""
    model = complex_lattice_model
    structure = model.template_structure.copy()
    occ = model.get_occ_from_structure(structure)
    # All sites should be occupied since no vacancies
    expected_occ = [0] * 5
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_complex_with_vacancies(complex_lattice_model):
    """Test get_occ_from_structure with a complex structure with selective vacancies."""
    model = complex_lattice_model
    structure = model.template_structure.copy()
    # Remove some specific sites to create vacancies
    structure.remove_sites([1, 4])  # Remove O at [0.25,0,0] and Cl at [0.5,0.5,0.5]
    occ = model.get_occ_from_structure(structure)
    
    expected_occ = [
        0,   # Na at [0,0,0]: occupied
        1,     # O at [0.25,0,0]: vacant (removed)
        0,   # Na at [0.5,0.5,0]: occupied
        0,   # Cl at [0.5,0,0]: occupied
        1      # Cl at [0.5,0.5,0.5]: vacant (removed)
    ]
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_returns_species_indices(simple_lattice_model):
    """Occupied sites get index 0 (Na), the removed site its vacancy index 1."""
    model = simple_lattice_model
    structure = model.template_structure.copy()
    structure.remove_sites([0])  # Remove one site
    occ = model.get_occ_from_structure(structure)

    assert occ.dtype == np.int64
    assert occ.tolist() == [1, 0]

def test_get_occ_from_structure_error_handling(simple_lattice_model):
    """Test error handling for incompatible structures."""
    model = simple_lattice_model
    
    # Create a completely different structure that shouldn't match
    different_lattice = Lattice.cubic(10.0)  # Very different lattice parameter
    incompatible_structure = Structure(
        different_lattice,
        ["K", "F"],  # Different species
        [[0, 0, 0], [0.5, 0.5, 0.5]]
    )

    with pytest.raises(ValueError, match=r"is not this cell .* within 5%"):
        model.get_occ_from_structure(incompatible_structure)

def test_get_occ_from_structure_automatic_supercell_detection(simple_lattice_model):
    """Test automatic supercell detection without explicit sc_matrix."""
    model = simple_lattice_model
    supercell_structure = model.template_structure.copy()
    supercell_structure.make_supercell([2, 2, 1])  # 2x2x1 supercell

    # Don't provide sc_matrix - let it be detected automatically
    occ = model.get_occ_from_structure(supercell_structure)

    # Should have 8 sites all occupied
    expected_occ = [0] * 8
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_partial_occupancy_supercell(simple_lattice_model):
    """Test supercell with partial occupancy (some vacancies)."""
    model = simple_lattice_model
    supercell_structure = model.template_structure.copy()
    supercell_structure.make_supercell([2, 2, 1])  # 2x2x1 supercell = 8 sites
    
    # Remove every other site to create a checkerboard pattern
    supercell_structure.remove_sites([1, 3, 5, 7])
    
    occ = model.get_occ_from_structure(supercell_structure, 
                                     sc_matrix=np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]]))
    
    # Should have alternating occupied/vacant pattern
    expected_occ = [
        0,   # Site 0: occupied
        1,     # Site 1: vacant
        0,   # Site 2: occupied  
        1,     # Site 3: vacant
        0,   # Site 4: occupied
        1,     # Site 5: vacant
        0,   # Site 6: occupied
        1      # Site 7: vacant
    ]
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_explicit_site_mapping(simple_lattice_model):
    """Test explicit structure-site to template-site mapping for a supercell."""
    model = simple_lattice_model
    sc_matrix = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    supercell_template = model.template_structure.copy()
    supercell_template.make_supercell(sc_matrix)

    selected_indices = [6, 0, 2]
    structure = Structure(
        supercell_template.lattice,
        [supercell_template[index].specie for index in selected_indices],
        [supercell_template[index].frac_coords for index in selected_indices],
    )

    occ = model.get_occ_from_structure(
        structure,
        sc_matrix=sc_matrix,
        structure_site_mapping=selected_indices,
    )

    expected_occ = [1] * len(supercell_template)
    for index in selected_indices:
        expected_occ[index] = 0
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"

def test_get_occ_from_structure_explicit_site_mapping_validation(simple_lattice_model):
    """Test validation errors for explicit site mappings."""
    model = simple_lattice_model
    structure = model.template_structure.copy()

    with pytest.raises(ValueError, match="structure_site_mapping length"):
        model.get_occ_from_structure(structure, structure_site_mapping=[0])

    with pytest.raises(ValueError, match="outside the supercell template"):
        model.get_occ_from_structure(structure, structure_site_mapping=[0, 2])

    with pytest.raises(ValueError, match="multiple atoms map"):
        model.get_occ_from_structure(structure, structure_site_mapping=[0, 0])

def test_get_occ_from_structure_matches_periodic_boundary():
    """Test automatic site matching across periodic fractional boundaries."""
    lattice = Lattice.cubic(5.0)
    template_structure = Structure(lattice, ["Na"], [[0, 0, 0]])
    model = LatticeStructure(
        template_structure=template_structure,
        site_mapping={"Na": ["Na", "X"]},
    )
    wrapped_structure = Structure(lattice, ["Na"], [[0.999, 0, 0]])

    occ = model.get_occ_from_structure(wrapped_structure, tol=0.01)

    assert np.array_equal(occ, [0])

def test_get_occ_from_structure_tolerance_sensitivity(simple_lattice_model):
    """Test that tolerance settings work correctly."""
    model = simple_lattice_model
    structure = model.template_structure.copy()
    
    # Slightly perturb one atom position
    structure.translate_sites([0], [0.001, 0.001, 0.001])  # Small displacement
    
    # tol is in Angstrom; the atom moved by 0.005 Angstrom
    occ = model.get_occ_from_structure(structure, tol=0.1)
    expected_occ = [0] * 2
    assert np.array_equal(occ, expected_occ), f"Expected {expected_occ}, got {occ.tolist()}"
    
    # Should fail with very tight tolerance
    with pytest.raises(ValueError, match="more than 0.0001 Angstrom from every site"):
        model.get_occ_from_structure(structure, tol=0.0001)

def test_get_occ_from_structure_like_test_py_example(complex_lattice_model):
    """Test similar to the working example in test.py."""
    model = complex_lattice_model
    
    # Create an input structure similar to test.py
    lattice = Lattice.cubic(5.0)
    input_structure = Structure(lattice, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    supercell_shape = (2, 2, 1)  
    input_structure.make_supercell(scaling_matrix=supercell_shape)
    
    # Get occupation from this input structure 
    occ = model.get_occ_from_structure(input_structure, sc_matrix=np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]]))
    
    # Check that we get reasonable results
    assert len(occ) == len(model.template_structure) * 4  # 2x2x1 supercell = 4x template sites
    assert set(occ.tolist()) <= {0, 1}

    # Count occupied vs vacant sites
    n_occupied = int(np.count_nonzero(occ == 0))
    n_vacant = int(np.count_nonzero(occ == 1))
    assert n_occupied + n_vacant == len(occ)
    assert n_occupied > 0  # Should have some occupied sites

def test_get_occ_from_structure_different_species_subset(complex_lattice_model):
    """Test with input structure that's a subset with different species composition."""
    model = complex_lattice_model
    
    # Create structure with only some of the species from template
    lattice = Lattice.cubic(5.0)
    partial_structure = Structure(
        lattice, 
        ["Na", "Cl", "Cl"], 
        [[0, 0, 0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.5]]
    )
    
    occ = model.get_occ_from_structure(partial_structure)
    
    # Should have 5 sites total (template size)
    assert len(occ) == 5
    
    # Check specific pattern
    expected_pattern = [
        0,   # Na at [0,0,0] 
        1,     # O at [0.25,0,0] - not in input
        1,     # Na at [0.5,0.5,0] - not in input
        0,   # Cl at [0.5,0,0]
        0    # Cl at [0.5,0.5,0.5]
    ]
    assert np.array_equal(occ, expected_pattern), f"Expected {expected_pattern}, got {occ.tolist()}"


def test_get_occ_from_structure_allowed_substitution_is_mismatch():
    lattice = Lattice.cubic(5.0)
    template_structure = Structure(lattice, ["Si"], [[0, 0, 0]])
    model = LatticeStructure(
        template_structure=template_structure,
        site_mapping={"Si": ["Si", "P"]},
    )
    substituted_structure = Structure(lattice, ["P"], [[0, 0, 0]])

    occ = model.get_occ_from_structure(substituted_structure)

    assert np.array_equal(occ, [1])


def test_get_occ_from_structure_state_indices():
    lattice = Lattice.cubic(5.0)
    template_structure = Structure(lattice, ["Si"], [[0, 0, 0]])
    model = LatticeStructure(
        template_structure=template_structure,
        site_mapping={"Si": ["Si", "P"]},
    )

    matching_structure = Structure(lattice, ["Si"], [[0, 0, 0]])
    substituted_structure = Structure(lattice, ["P"], [[0, 0, 0]])
    vacant_structure = Structure(lattice, [], [])

    assert np.array_equal(model.get_occ_from_structure(matching_structure), [0])
    assert np.array_equal(model.get_occ_from_structure(substituted_structure), [1])
    # An empty Si/P site is an error, not a P.
    with pytest.raises(ValueError, match="has no atom and no vacancy state"):
        model.get_occ_from_structure(vacant_structure)


def test_get_occ_from_structure_rejects_unallowed_species():
    lattice = Lattice.cubic(5.0)
    template_structure = Structure(lattice, ["Na"], [[0, 0, 0]])
    model = LatticeStructure(
        template_structure=template_structure,
        site_mapping={"Na": ["Na", "X"]},
    )
    wrong_species_structure = Structure(lattice, ["K"], [[0, 0, 0]])

    with pytest.raises(ValueError, match="not allowed"):
        model.get_occ_from_structure(wrong_species_structure)
