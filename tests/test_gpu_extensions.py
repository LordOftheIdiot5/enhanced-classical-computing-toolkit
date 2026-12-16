"""Small CPU checks plus optional CUDA smoke tests; not performance benchmarks."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ect.sparse_solver import GPUSparseAnnealer
    from ect.batched_gpu_annealer import BatchedGPUAnnealer
    from ect.memory_manager import CPUGPUMessagePassing


@unittest.skipIf(torch is None, "PyTorch is not installed")
class GPUExtensionTests(unittest.TestCase):
    def check_sparse(self, device):
        rows = [0, 1, 1, 2]
        cols = [1, 0, 2, 1]
        weights = [1., 1., -2., -2.]
        result = GPUSparseAnnealer(device).solve(rows, cols, weights, 3, n_sweeps=20)
        s = result["spins"]
        self.assertEqual(s.shape, (3,))
        self.assertTrue(np.all(np.isin(s, [-1, 1])))
        self.assertAlmostEqual(result["energy"], -s[0]*s[1] + 2*s[1]*s[2])
        self.assertGreater(result["throughput_sweeps_per_sec"], 0)

    def check_batch(self, device):
        J = np.array([[0., 1., 0.], [1., 0., -2.], [0., -2., 0.]], dtype=np.float32)
        annealer = BatchedGPUAnnealer(seed=42)
        kwargs = dict(n_replicas=4, n_sweeps=20, device=device)
        result = annealer.torch_anneal_batched(J, **kwargs)
        s = result["spins"]
        self.assertEqual(s.shape, (3,))
        self.assertTrue(np.all(np.isin(s, [-1, 1])))
        self.assertAlmostEqual(result["energy"], -0.5 * s @ J @ s)
        self.assertEqual(result["n_replicas"], 4)
        np.testing.assert_array_equal(s, annealer.torch_anneal_batched(J, **kwargs)["spins"])

    def check_cache(self, device):
        cache = CPUGPUMessagePassing(device)
        data = np.arange(6, dtype=np.float32).reshape(2, 3)
        tensor = cache.send_to_gpu("matrix", data)
        self.assertIs(tensor, cache.get_cached("matrix"))
        tensor.add_(1)
        np.testing.assert_array_equal(cache.send_to_cpu("matrix"), data + 1)
        self.assertEqual(len(cache.transfer_log), 2)
        cache.clear_cache()
        self.assertEqual(cache.cpu_cache, {})
        with self.assertRaises(KeyError):
            cache.get_cached("matrix")

    def test_sparse_cpu(self):
        self.check_sparse("cpu")

    def test_sparse_single_node(self):
        result = GPUSparseAnnealer("cpu").solve([], [], [], 1, n_sweeps=1)
        self.assertEqual(result["spins"].shape, (1,))
        self.assertEqual(result["energy"], 0.0)

    def test_batched_cpu(self):
        self.check_batch("cpu")

    def test_cache_cpu(self):
        self.check_cache("cpu")

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            GPUSparseAnnealer("cpu").solve([0], [2], [1], 2)
        with self.assertRaises(ValueError):
            BatchedGPUAnnealer().torch_anneal_batched(np.zeros((2, 3)), device="cpu")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_smoke(self):
        self.check_sparse("cuda")
        self.check_batch("cuda")
        self.check_cache("cuda")


if __name__ == "__main__":
    unittest.main()
