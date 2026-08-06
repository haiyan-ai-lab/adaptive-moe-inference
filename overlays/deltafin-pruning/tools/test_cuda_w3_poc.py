from pathlib import Path
import unittest

import numpy as np
import torch

import benchmark_cuda_w3_poc as bench
import int3_expert_poc as w3


LIBRARY = Path(__file__).with_name("libk3w3poc.so")


class CudaW3PocTest(unittest.TestCase):
    def test_build_targets_native_gb10(self):
        source = Path(__file__).with_name("build_cuda_w3_poc.sh").read_text()
        self.assertIn("arch=compute_121,code=sm_121", source)

    @unittest.skipUnless(
        torch.cuda.is_available() and LIBRARY.is_file(),
        "CUDA W3 PoC library unavailable",
    )
    def test_native_tiny_known_answer(self):
        rng = np.random.default_rng(17)
        matrix = rng.normal(size=(3, 32)).astype(np.float32)
        packed, scales = w3.quantize_symmetric_w3(
            matrix, 32, method="mse"
        )
        dequantized = w3.dequantize_symmetric_w3(
            packed, scales, matrix.shape, 32
        )
        activation = rng.normal(size=32).astype(np.float32)
        expected = dequantized @ activation
        device = torch.device("cuda:0")
        p = torch.from_numpy(packed).to(device)
        s = torch.from_numpy(scales).to(device)
        x = torch.from_numpy(activation).to(device)
        out = torch.empty(3, dtype=torch.float32, device=device)
        library = bench._load_w3(LIBRARY)
        status = library.k3_cuda_w3_gemv(
            bench._ptr(p), bench._ptr(s), bench._ptr(x), bench._ptr(out),
            3, 32, 32, bench._stream_ptr(),
        )
        self.assertEqual(status, 0, library.k3_cuda_w3_last_error().decode())
        torch.cuda.synchronize()
        np.testing.assert_allclose(
            out.cpu().numpy(), expected, rtol=2e-5, atol=2e-5
        )


if __name__ == "__main__":
    unittest.main()
