import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scalar import hamiltonian


class GroundStateCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)

    def solve(self, qubits=1, coupling=0.2, cutoff=0.45, use_cache=True):
        return hamiltonian._get_ground_state(
            lamb=coupling, nsite_root=2, n_qubit=qubits, phi_max=cutoff,
            cache_dir=self.cache, use_cache=use_cache,
        )

    def test_qubits_per_site_and_legacy_files(self):
        legacy = self.cache / "ground_state_nsr2_lamb0.20_phimax0.450.npz"
        np.savez(legacy, vector=np.ones(16), energy=-999.)
        small, energy = self.solve()
        self.assertNotEqual(energy, -999.)
        large, energy = self.solve(qubits=2)
        _, uncached = self.solve(qubits=2, use_cache=False)
        self.assertEqual(len(small.data), 16)
        self.assertEqual(len(large.data), 256)
        self.assertAlmostEqual(energy, uncached)
        self.assertTrue(legacy.exists())

    def test_close_parameters_and_repeat_hits(self):
        cases = [{}, {"coupling": 0.2001}, {"cutoff": 0.4501}]
        energies = [self.solve(**case)[1] for case in cases]
        self.assertEqual(len(list(self.cache.glob("*.npz"))), 3)
        with patch.object(hamiltonian, "generate_hamiltonian") as generate:
            for case, expected in zip(cases, energies):
                self.assertEqual(self.solve(**case)[1], expected)
            generate.assert_not_called()

    def test_wrong_shape_is_recomputed(self):
        _, energy = self.solve()
        cache_file, = self.cache.glob("*.npz")
        np.savez(cache_file, vector=np.ones(4), energy=-999.)
        state, recovered = self.solve()
        self.assertEqual(len(state.data), 16)
        self.assertAlmostEqual(recovered, energy)
