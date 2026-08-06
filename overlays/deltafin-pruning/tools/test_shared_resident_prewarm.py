import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import spine_fast


class SharedResidentPrewarmTest(unittest.TestCase):
    def setUp(self):
        self.old_limit = spine_fast._SHARED_RESIDENT_LIMIT
        spine_fast._SHARED_RESIDENT_LIMIT = 1024
        spine_fast.reset_shared_resident_cache()

    def tearDown(self):
        spine_fast.reset_shared_resident_cache()
        spine_fast._SHARED_RESIDENT_LIMIT = self.old_limit

    def test_reads_only_shared_jobs_and_second_call_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shared = root / "layer.shared_experts.weight.i8"
            fixed = root / "layer.self_attn.weight.i8"
            shared.write_bytes(b"shared")
            fixed.write_bytes(b"fixed!")
            layout = {
                "jobs": [
                    (str(shared), 0, 0, 0, 6),
                    (str(fixed), 0, 0, 6, 6),
                ]
            }
            first = spine_fast.prewarm_shared_resident(
                [("language_model.model.layers.1.", layout)], nocache=False
            )
            second = spine_fast.prewarm_shared_resident(
                [("language_model.model.layers.1.", layout)], nocache=False
            )
        self.assertEqual(first["resident_bytes"], 6)
        self.assertEqual(first["entries"], 1)
        self.assertEqual(first["layers"], 1)
        self.assertEqual(first["prewarm_bytes"], 6)
        self.assertEqual(second["resident_bytes"], 6)
        self.assertEqual(second["admissions"], 1)
        self.assertEqual(second["prewarm_calls"], 2)


if __name__ == "__main__":
    unittest.main()
