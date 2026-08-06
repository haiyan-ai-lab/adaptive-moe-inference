import tempfile
import unittest
from pathlib import Path

from tools import expert_io_layer_poc as poc


class ExpertIoLayerPocTests(unittest.TestCase):
    def test_build_and_modes_preserve_bytes(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for eid, payload in enumerate((b"abcd", b"efgh", b"ijkl")):
                (root / f"L7-E{eid}.bin").write_bytes(payload)
            packed = root / "layer.pack"
            manifest = root / "layer.json"
            result = poc.build_pack(root, 7, 3, packed, manifest)
            self.assertTrue(result["complete"])
            self.assertEqual(packed.read_bytes(), b"abcdefghijkl")
            self.assertEqual(result["expert_span"], 4)

    def test_inventory_rejects_mixed_sizes(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "L1-E0.bin").write_bytes(b"a")
            (root / "L1-E1.bin").write_bytes(b"bb")
            with self.assertRaises(ValueError):
                poc.inventory(root, 1, 2)


if __name__ == "__main__":
    unittest.main()
