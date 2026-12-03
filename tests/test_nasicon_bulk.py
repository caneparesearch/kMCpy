import unittest
import numpy as np
import json
import pytest
import os

pytestmark = [pytest.mark.nasicon, pytest.mark.integration]

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "files")


class TestNASICONbulk(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _run_in_tmp_path(self, tmp_path, monkeypatch):
        """Run in a temporary directory so generated files stay out of the repo."""
        monkeypatch.chdir(tmp_path)
        self.tmp_path = tmp_path

    def test_cluster_matcher(self):
        print("cluster matcher testing")

        import numpy as np
        from kmcpy.structure.cluster import Cluster, ClusterMatcher

        from kmcpy.io.cif import load_labeled_structure_from_cif
        from kmcpy.structure.neighbors import (
            get_cutoff_neighbor_info,
            prepare_cutoff_neighbor_lookup,
        )

        nasicon = load_labeled_structure_from_cif(
            f"{file_path}/EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif", primitive=True
        )

        center_Na1 = [0, 1]
        local_env_lookup = prepare_cutoff_neighbor_lookup(
            {("Na+", "Na+"): 4, ("Na+", "Si4+"): 4}
        )

        reference_neighbor_sequences = sorted(
            sorted(
                get_cutoff_neighbor_info(nasicon, center_Na1[0], local_env_lookup),
                key=lambda x: x["wyckoff_sequence"],
            ),
            key=lambda x: x["label"],
        )

        np.set_printoptions(precision=2, suppress=True)
        reference_neighbor = Cluster.from_neighbor_info(
            reference_neighbor_sequences
        )

        print(reference_neighbor.signature)
        print(reference_neighbor.distance_matrix)

        wrong_sequence_neighbor = sorted(
            sorted(
                get_cutoff_neighbor_info(nasicon, center_Na1[1], local_env_lookup),
                key=lambda x: x["wyckoff_sequence"],
            ),
            key=lambda x: x["label"],
        )

        self.assertFalse(
            np.allclose(
                Cluster.from_neighbor_info(
                    wrong_sequence_neighbor
                ).distance_matrix,
                reference_neighbor.distance_matrix,
                rtol=0.01,
                atol=0.01,
            )
        )

        match = ClusterMatcher(reference_neighbor, rtol=0.01).match(
            Cluster.from_neighbor_info(wrong_sequence_neighbor)
        )
        resorted_wrong_sequence = [
            wrong_sequence_neighbor[index]
            for index in match.reference_to_candidate
        ]

        resorted_neighbor = Cluster.from_neighbor_info(
            resorted_wrong_sequence
        )

        self.assertTrue(
            np.allclose(
                reference_neighbor.distance_matrix,
                resorted_neighbor.distance_matrix,
                rtol=0.01,
                atol=0.01,
            )
        )

    def test_generate_events(self):
        mobile_ion_identifiers = ("Na1", "Na2")
        structure_file = (
            f"{file_path}/EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
        )
        local_env_cutoff_dict = {("Na+", "Na+"): 4, ("Na+", "Si4+"): 4}
        from kmcpy.event.generators import EventGenerator

        generator = EventGenerator()
        generator.generate_events(
            structure_file=structure_file,
            local_env_cutoff_dict=local_env_cutoff_dict,
            mobile_ion_identifiers=mobile_ion_identifiers,
            site_mapping={"Na": ["Na", "X"], "Zr": "Zr", "Si": ["Si", "P"], "O": "O"},
            distance_matrix_rtol=0.01,
            distance_matrix_atol=0.01,
            find_nearest_if_fail=False,
            convert_to_primitive_cell=False,
            export_local_env_structure=True,
            supercell_shape=[2, 1, 1],
            event_file=str(self.tmp_path / "events.json"),
        )

        reference_local_env_dict = generator.generate_events(
            structure_file=structure_file,
            local_env_cutoff_dict=local_env_cutoff_dict,
            mobile_ion_identifiers=mobile_ion_identifiers,
            site_mapping={"Na": ["Na", "X"], "Zr": "Zr", "Si": ["Si", "P"], "O": "O"},
            distance_matrix_rtol=0.01,
            distance_matrix_atol=0.01,
            find_nearest_if_fail=False,
            convert_to_primitive_cell=True,
            export_local_env_structure=True,
            supercell_shape=[2, 1, 1],
            event_file=str(self.tmp_path / "events.json"),
        )

        print("reference_local_env_dict:", reference_local_env_dict)

        from kmcpy.event import EventLibrary

        # The fixture is a pre-0.5 event file (a list of event dictionaries):
        # it loads, and has the same events (0.5 orders them by cell) and metadata.
        expected = EventLibrary.from_file(f"{file_path}/input/events.json")
        generated = EventLibrary.from_file(str(self.tmp_path / "events.json"))

        def rows(library):
            return sorted((e.mobile_site_indices, e.local_site_indices) for e in library.events)

        assert rows(generated) == rows(expected)
        n_cells = 2
        assert np.all(np.diff(generated.mobile_site_indices[:, 0] % n_cells) >= 0)
        # The fixture's metadata is the per-site format from before 0.5 (v1): same order.
        from kmcpy.structure.active_site_order import ActiveSiteOrder

        self.assertEqual(ActiveSiteOrder.from_dict(generated.index_metadata), ActiveSiteOrder.from_dict(expected.index_metadata))
        ActiveSiteOrder.from_dict(generated.index_metadata).assert_same_order(expected.index_metadata)
        # Dependencies: the events using either end site of an event.
        events = generated.events
        for index, event in enumerate(events):
            ends = set(event.mobile_site_indices)
            expected_dependencies = [
                other_index
                for other_index, other in enumerate(events)
                if ends & {*other.mobile_site_indices, *other.local_site_indices}
            ]
            self.assertEqual(generated.get_dependent_events(index), expected_dependencies)

        self.assertGreaterEqual(len(reference_local_env_dict), 1)

    def test_generate_local_cluster_exapnsion(self):
        from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
        from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
        from kmcpy.io.cif import load_labeled_structure_from_cif
        structure = load_labeled_structure_from_cif(
            filename=f"{file_path}/EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
            primitive=True,
        )
        local_lattice_structure = LocalLatticeStructure(template_structure=structure,center=0, cutoff=4.0,site_mapping={"Na": ["Na", "X"],"Zr":"Zr","Si":["Si","P"],"O":"O"})
        a = LocalClusterExpansion.build(local_lattice_structure, cluster_cutoffs={2: 6, 3: 6})
        a.to(str(self.tmp_path / "lce.json"))
        reloaded = LocalClusterExpansion.from_file(str(self.tmp_path / "lce.json"))
        self.assertEqual(reloaded.get_orbit_fingerprints(), a.get_orbit_fingerprints())

    def test_fitting(self):
        from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
        import numpy as np

        fit_dir = f"{file_path}/fitting/local_cluster_expansion"
        _, y_pred, y_true = LocalClusterExpansion().fit_correlations(
            np.loadtxt(f"{fit_dir}/correlation_matrix.txt"),
            np.loadtxt(f"{fit_dir}/e_kra.txt"),
            weights=np.loadtxt(f"{fit_dir}/weight.txt"),
            alpha=1.5,
        )
        print("fitting", y_pred, y_true)
        self.assertTrue(np.allclose(y_pred, y_true, rtol=0.3, atol=10.0))

    def test_kmc_reproduces_the_published_values(self):
        """The fitted NASICON model run from the bundled inputs (seeded)."""
        import numpy as np

        import kmcpy

        lattice = kmcpy.LatticeStructure.from_cif(
            f"{file_path}/EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
            {"Na": ["Na", "X"], "Zr": "Zr", "Si": ["Si", "P"], "O": "O"},
            primitive=True,
        ).make_supercell((2, 1, 1))
        results = kmcpy.Simulation(
            lattice,
            events=f"{file_path}/input/events.json",
            model=f"{file_path}/input/model.json",
            occupation=f"{file_path}/input/initial_state.json",
            temperature=298,
            attempt_frequency=5e12,
            equilibration_passes=1,
            kmc_passes=100,
            random_seed=12345,
            name="NASICON_Test",
        ).run()

        # The published values are measured from the start of the run.
        start = results.transport("start")
        last = [results.time, results.msd] + [
            getattr(start, name)
            for name in ("jump_diffusivity", "tracer_diffusivity",
                         "conductivity", "havens_ratio", "correlation_factor")
        ]
        expected = (
            1.1193006038758543e-06,
            307.37444494263616,
            1.4630573145769372e-08,
            4.5768825621743376e-09,
            1.1823906621661553,
            0.312830024946617,
            0.21998150220477225,
        )
        self.assertTrue(np.allclose(last, expected, rtol=0.01, atol=0.01), last)


if __name__ == "__main__":
    unittest.main()
