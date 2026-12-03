import unittest

import numpy as np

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

    def _lattice(self, shape):
        import kmcpy

        return kmcpy.LatticeStructure.from_cif(
            f"{file_path}/Na3SbS4_cubic.cif", {"Na": ["Na", "X"], "Sb": "Sb", "S": "S"}
        ).make_supercell(shape)

    def test_generate_events(self):
        import kmcpy

        lattice = self._lattice((3, 3, 3))
        events = kmcpy.HopEvents(cutoffs={("Na+", "Na+"): 5, ("Na+", "Sb5+"): 4}, site="Na1").generate(lattice)
        # Every Na site is alike: the same number of hops and environment sites each.
        n_na = sum(1 for site in lattice.template_structure if site.properties.get("label") == "Na1") * 27
        self.assertEqual(len(events) % n_na, 0)
        self.assertEqual(len(set(np.diff(events.local_offsets).tolist())), 1)
        np.testing.assert_array_equal(np.bincount(events.mobile_site_indices[:, 0]), len(events) // n_na)

    def test_generate_events_for_every_mobile_site(self):
        import kmcpy

        lattice = self._lattice((2, 2, 2))
        by_label = kmcpy.HopEvents(cutoff=5.0, site="Na1").generate(lattice)
        every_site = kmcpy.HopEvents(cutoff=5.0).generate(lattice)
        np.testing.assert_array_equal(every_site.mobile_site_indices, by_label.mobile_site_indices)
        np.testing.assert_array_equal(every_site.local_sites, by_label.local_sites)

    def test_generate_local_cluster_expansion(self):
        from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
        from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
        from kmcpy.io.cif import load_labeled_structure_from_cif

        structure = load_labeled_structure_from_cif(
            filename=f"{file_path}/Na3SbS4_cubic.cif", primitive=True
        )
        local_lattice_structure = LocalLatticeStructure(template_structure=structure, center=0, cutoff=5,
                                     site_mapping={"Na": ["Na", "X"], "Sb": "Sb", "S": "S"})
        a = LocalClusterExpansion.build(local_lattice_structure, cluster_cutoffs={2: 6, 3: 6})
        self.assertGreater(len(a.cluster_space.orbits), 0)


if __name__ == "__main__":
    unittest.main()
