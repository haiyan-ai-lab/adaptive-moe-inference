import unittest

import numpy as np

import int3_expert_poc as w3


class Int3ExpertPocTest(unittest.TestCase):
    def test_uint3_pack_roundtrip(self):
        codes = np.arange(64, dtype=np.uint8) % 8
        packed = w3.pack_u3(codes)
        self.assertEqual(packed.nbytes, 24)
        np.testing.assert_array_equal(w3.unpack_u3(packed, 64), codes)

    def test_groupwise_quant_roundtrip_and_budget(self):
        matrix = np.linspace(-3.0, 3.0, 2 * 32, dtype=np.float32).reshape(2, 32)
        packed, scales = w3.quantize_symmetric_w3(matrix, 32)
        restored = w3.dequantize_symmetric_w3(packed, scales, matrix.shape, 32)
        self.assertEqual(restored.shape, matrix.shape)
        self.assertEqual(packed.nbytes, matrix.size * 3 // 8)
        self.assertEqual(scales.dtype, np.float16)
        self.assertLess(np.linalg.norm(restored - matrix), np.linalg.norm(matrix))

    def test_zero_group_stays_zero(self):
        matrix = np.zeros((3, 64), dtype=np.float32)
        packed, scales = w3.quantize_symmetric_w3(matrix, 64)
        restored = w3.dequantize_symmetric_w3(packed, scales, matrix.shape, 64)
        np.testing.assert_array_equal(restored, matrix)

    def test_mse_scale_does_not_increase_weight_error(self):
        rng = np.random.default_rng(7)
        matrix = rng.normal(size=(4, 64)).astype(np.float32)
        packed_a, scales_a = w3.quantize_symmetric_w3(
            matrix, 32, method="absmax"
        )
        packed_m, scales_m = w3.quantize_symmetric_w3(
            matrix, 32, method="mse"
        )
        absmax = w3.dequantize_symmetric_w3(
            packed_a, scales_a, matrix.shape, 32
        )
        mse = w3.dequantize_symmetric_w3(
            packed_m, scales_m, matrix.shape, 32
        )
        self.assertLessEqual(
            np.sum((mse - matrix) ** 2),
            np.sum((absmax - matrix) ** 2) * 1.0001,
        )

    def test_invalid_shape_and_code_count(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            w3.quantize_symmetric_w3(np.zeros((1, 33), np.float32), 32)
        with self.assertRaisesRegex(ValueError, "divisible"):
            w3.pack_u3(np.zeros(7, np.uint8))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            w3.quantize_symmetric_w3(
                np.zeros((1, 32), np.float32), 32, method="unknown"
            )

    def test_row_codebook_roundtrip_and_budget(self):
        rng = np.random.default_rng(11)
        matrix = rng.normal(size=(4, 64)).astype(np.float32)
        packed, codebook = w3.quantize_row_codebook_w3(matrix)
        restored = w3.dequantize_row_codebook_w3(
            packed, codebook, matrix.shape
        )
        self.assertEqual(restored.shape, matrix.shape)
        self.assertEqual(packed.nbytes, matrix.size * 3 // 8)
        self.assertEqual(codebook.shape, (4, 8))
        self.assertEqual(codebook.dtype, np.float16)
        self.assertLess(np.linalg.norm(restored - matrix), np.linalg.norm(matrix))


if __name__ == "__main__":
    unittest.main()
