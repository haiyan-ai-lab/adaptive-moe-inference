import unittest
from unittest import mock

from tools import fetch_v2


class FetchPreadDirectTests(unittest.TestCase):
    def test_direct_read_sets_flag_and_skips_cache_hints(self):
        slot = object.__new__(fetch_v2._Slot)
        slot.mv = memoryview(bytearray(4096))
        old_count = fetch_v2.stats["pread_direct_reads"]

        def fill(_fd, views, _offset):
            views[0][:] = b"x" * len(views[0])
            return len(views[0])

        with mock.patch.object(fetch_v2, "EXPERT_SPAN", 4096), \
                mock.patch.object(fetch_v2, "PREAD_DIRECT", True), \
                mock.patch.object(fetch_v2.os, "O_DIRECT", 0x4000,
                                  create=True), \
                mock.patch.object(fetch_v2.os, "open", return_value=7) as op, \
                mock.patch.object(fetch_v2.os, "preadv", side_effect=fill), \
                mock.patch.object(fetch_v2.os, "close") as close, \
                mock.patch.object(fetch_v2, "_apply_pread_nocache") as before, \
                mock.patch.object(fetch_v2, "_drop_linux_pread_cache") as after:
            slot.read("expert.bin")

        op.assert_called_once_with("expert.bin", fetch_v2.os.O_RDONLY | 0x4000)
        close.assert_called_once_with(7)
        before.assert_not_called()
        after.assert_not_called()
        self.assertEqual(
            fetch_v2.stats["pread_direct_reads"], old_count + 1
        )


if __name__ == "__main__":
    unittest.main()
