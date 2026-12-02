import unittest

import pytest
import os

pytestmark = pytest.mark.integration

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, 'files')

class TestNa3SbS4(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _run_in_tmp_path(self, tmp_path, monkeypatch):
        """Run in a temporary directory so generated files stay out of the repo."""
        monkeypatch.chdir(tmp_path)
        self.tmp_path = tmp_path

    def test_generate_events_infers_identifier_kind(self):
        from kmcpy.event import EventGenerator

        generator = EventGenerator()
        self.assertEqual(
            generator._infer_site_selection_kind(("Na+", "Na+"), ["Na"]),
            "species",
        )
        self.assertEqual(
            generator._infer_site_selection_kind(("Na1", "Na2"), ["Na"]),
            "label",
        )

    def test_generate_events(self):
        structure_file = f"{file_path}/Na3SbS4_cubic.cif"
        local_env_cutoff_dict = {("Na+", "Na+"): 5, ("Na+", "Sb5+"): 4}
        from kmcpy.event import EventGenerator

        reference_local_env_dict = EventGenerator().generate_events(
            structure_file=structure_file,
            local_env_cutoff_dict=local_env_cutoff_dict,
            mobile_ion_identifiers=("Na1", "Na1"),
            site_mapping={"Na": ["Na", "X"], "Sb": "Sb", "S": "S"},
            distance_matrix_rtol=0.01,
            distance_matrix_atol=0.01,
            find_nearest_if_fail=False,
            convert_to_primitive_cell=False,
            export_local_env_structure=True,
            supercell_shape=[3, 3, 3],
            event_file=str(self.tmp_path / "events.json"),
        )

        self.assertEqual(
            len(reference_local_env_dict), 1
        )  # only one type of local environment should be found. If more than 1, raise error.

    def test_generate_events_with_new_style_arguments(self):
        structure_file = f"{file_path}/Na3SbS4_cubic.cif"

        from kmcpy.event import EventGenerator

        reference_local_env_dict = EventGenerator().generate_events(
            structure_file=structure_file,
            site_mapping={"Na": ["Na", "X"], "Sb": "Sb", "S": "S"},
            local_env_cutoff=5.0,
            supercell_shape=[2, 2, 2],
            event_file=str(self.tmp_path / "events.json"),
            rtol=0.01,
            atol=0.01,
        )

        self.assertGreaterEqual(len(reference_local_env_dict), 1)

    def test_generate_local_cluster_expansion(self):
        from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
        from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
        from kmcpy.io.cif import load_labeled_structure_from_cif

        structure = load_labeled_structure_from_cif(
            filename=f"{file_path}/Na3SbS4_cubic.cif", primitive=True
        )
        a = LocalClusterExpansion()
        local_lattice_structure = LocalLatticeStructure(template_structure=structure, center=0, cutoff=5,
                                     site_mapping={"Na": ["Na", "X"], "Sb": "Sb", "S": "S"},
                                     basis_type="chebyshev")
        a.build(
            local_lattice_structure=local_lattice_structure,
            cutoff_cluster=[6, 6, 0],
        )
        self.assertGreater(len(a.orbits), 0)


if __name__ == "__main__":
    unittest.main()
