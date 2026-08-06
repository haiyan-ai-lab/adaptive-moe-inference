"""Lifecycle gates for fetch_v2's opt-in CUDA direct-pread handshake.

Most tests use bytearray backings and fake CUDA events: no torch import, CUDA
context, model load, or network access.  One small conditional test proves that
os.preadv writes exact bytes into a real torch pinned tensor.
"""

import builtins
import os
import tempfile
import unittest
from unittest import mock

try:
    import fetch_v2
except ImportError:
    from . import fetch_v2


class FakeEvent:
    def __init__(self, complete=False, synchronize_error=None):
        self.complete = complete
        self.synchronize_error = synchronize_error
        self.query_calls = 0
        self.synchronize_calls = 0

    def query(self):
        self.query_calls += 1
        return self.complete

    def synchronize(self):
        self.synchronize_calls += 1
        if self.synchronize_error is not None:
            raise self.synchronize_error
        self.complete = True


class SyncAll:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1


def fake_backing(span):
    storage = bytearray(span)
    return storage, storage


class DirectPoolTests(unittest.TestCase):
    SPAN = 4096

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def path(self, name, byte):
        path = os.path.join(self.tempdir.name, name)
        payload = bytes([byte]) * self.SPAN
        with open(path, "wb") as stream:
            stream.write(payload)
        return path, payload

    def pool(self, max_slots=2, synchronize_all=None):
        pool = fetch_v2._CudaDirectPool(
            max_slots=max_slots,
            workers=1,
            span=self.SPAN,
            backing_factory=fake_backing,
            synchronize_all=synchronize_all or SyncAll(),
        )
        self.addCleanup(pool.shutdown)
        return pool

    def test_multi_event_fence_and_idempotent_cleanup_reclaim_unconsumed(self):
        path0, payload0 = self.path("E0.bin", 0x31)
        path1, _payload1 = self.path("E1.bin", 0x52)
        pool = self.pool(max_slots=2)
        batch = pool.start([(0, path0), (1, path1)])

        lease = batch.take(0)
        self.assertEqual(bytes(lease.tensor), payload0)
        first = FakeEvent()
        second = FakeEvent()
        self.assertTrue(lease.release_after(first, second))
        self.assertTrue(batch.cleanup())
        self.assertFalse(batch.cleanup())

        snapshot = pool.snapshot()
        self.assertEqual(snapshot["states"][fetch_v2.CUDA_SLOT_FREE_FENCED], 1)
        self.assertEqual(snapshot["states"][fetch_v2.CUDA_SLOT_FREE_READY], 1)
        self.assertEqual(first.synchronize_calls, 0)
        self.assertEqual(second.synchronize_calls, 0)

    def test_stale_generation_and_double_release_do_not_recycle_new_owner(self):
        path, _payload = self.path("E0.bin", 0x63)
        pool = self.pool(max_slots=1)
        batch = pool.start([(0, path)])
        lease = batch.take(0)
        old_generation = lease.generation
        slot = lease._slot
        done = FakeEvent(complete=True)

        self.assertTrue(lease.release_after(done))
        self.assertFalse(lease.release_after(done))
        batch.cleanup()
        reserved = pool._reserve(1)
        self.assertIs(reserved[0][0], slot)
        self.assertGreater(reserved[0][1], old_generation)
        current_generation = reserved[0][1]

        self.assertFalse(pool.attach_fences(slot, old_generation, [done]))
        self.assertEqual(slot.generation, current_generation)
        self.assertEqual(slot.state, fetch_v2.CUDA_SLOT_READING)
        pool._abandon_read(slot, current_generation)

    def test_capacity_pressure_synchronizes_inflight_dma_before_reuse(self):
        path, payload = self.path("E0.bin", 0x74)
        pool = self.pool(max_slots=1)
        first_batch = pool.start([(0, path)])
        first_lease = first_batch.take(0)
        slot = first_lease._slot
        event = FakeEvent(complete=False)
        self.assertTrue(first_lease.release_after(event))
        first_batch.cleanup()

        second_batch = pool.start([(0, path)])
        self.assertEqual(event.query_calls, 1)
        self.assertEqual(event.synchronize_calls, 1)
        second_lease = second_batch.take(0)
        self.assertIs(second_lease._slot, slot)
        self.assertEqual(bytes(second_lease.tensor), payload)
        second_lease.release_after(FakeEvent(complete=True))
        second_batch.cleanup()

    def test_attach_failure_quarantines_slot_and_overflow_cannot_reuse_it(self):
        path, _payload = self.path("E0.bin", 0x85)
        sync_all = SyncAll()
        pool = self.pool(max_slots=1, synchronize_all=sync_all)
        batch = pool.start([(0, path)])
        lease = batch.take(0)
        valid = FakeEvent()

        with self.assertRaises(fetch_v2.CudaDirectPreadFenceError):
            lease.attach_fences([valid, object()])
        batch.cleanup()
        self.assertEqual(
            pool.snapshot()["states"],
            {fetch_v2.CUDA_SLOT_QUARANTINED: 1},
        )
        with self.assertRaises(fetch_v2.CudaDirectPreadCapacityError):
            pool.start([(0, path)])
        self.assertEqual(valid.synchronize_calls, 0)

        result = pool.shutdown()
        self.assertEqual(valid.synchronize_calls, 1)
        self.assertEqual(sync_all.calls, 1)
        self.assertEqual(result["released_slots"], 1)

    def test_shutdown_drains_all_fences_and_globally_syncs_unfenced_lease(self):
        path0, _payload0 = self.path("E0.bin", 0x96)
        path1, _payload1 = self.path("E1.bin", 0xA7)
        sync_all = SyncAll()
        pool = self.pool(max_slots=2, synchronize_all=sync_all)
        batch = pool.start([(0, path0), (1, path1)])
        lease0 = batch.take(0)
        lease1 = batch.take(1)
        event0 = FakeEvent()
        event1 = FakeEvent()
        lease0.release_after(event0, event1)
        # lease1 deliberately has no event; cleanup must quarantine it.
        batch.cleanup()

        result = pool.shutdown()
        self.assertEqual(event0.synchronize_calls, 1)
        self.assertEqual(event1.synchronize_calls, 1)
        self.assertEqual(sync_all.calls, 1)
        self.assertTrue(result["used_global_sync"])
        self.assertEqual(result["released_slots"], 2)
        self.assertIsNone(lease0.tensor)
        self.assertIsNone(lease1.tensor)
        self.assertEqual(pool.shutdown(), result)

    def test_read_failure_returns_slot_only_after_writer_settles(self):
        missing = os.path.join(self.tempdir.name, "missing.bin")
        pool = self.pool(max_slots=1)
        batch = pool.start([(7, missing)])
        with self.assertRaises(fetch_v2.CudaDirectPreadReadError):
            batch.take(7)
        self.assertEqual(
            pool.snapshot()["states"],
            {fetch_v2.CUDA_SLOT_FREE_READY: 1},
        )
        self.assertFalse(batch.cleanup())


class PublicHandshakeTests(unittest.TestCase):
    def test_disabled_and_missing_paths_fallback_without_torch_or_pool(self):
        real_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("fallback path imported torch")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded_import), \
                mock.patch.object(fetch_v2, "CUDA_DIRECT_PREAD", False), \
                mock.patch.object(fetch_v2, "_get_cuda_direct_pool") as get_pool:
            attempt = fetch_v2.begin_cuda_direct_pread(1, [2], dequant=False)
        self.assertFalse(attempt.available)
        self.assertTrue(attempt.fallback_reason.startswith("disabled:"))
        get_pool.assert_not_called()

        with mock.patch("builtins.__import__", side_effect=guarded_import), \
                mock.patch.object(fetch_v2, "CUDA_DIRECT_PREAD", True), \
                mock.patch.object(
                    fetch_v2, "_raw_file_valid",
                    side_effect=lambda _layer, eid: eid == 2,
                ), \
                mock.patch.object(fetch_v2, "_get_cuda_direct_pool") as get_pool:
            attempt = fetch_v2.begin_cuda_direct_pread(
                1, [2, 3], dequant=False
            )
        self.assertFalse(attempt.available)
        self.assertEqual(attempt.fallback_reason, "missing_or_invalid_bin:3")
        get_pool.assert_not_called()

    def test_dequant_and_duplicates_are_explicit_fallbacks(self):
        with mock.patch.object(fetch_v2, "CUDA_DIRECT_PREAD", True):
            dequant = fetch_v2.begin_cuda_direct_pread(1, [2], dequant=True)
            duplicate = fetch_v2.begin_cuda_direct_pread(
                1, [2, 2], dequant=False
            )
        self.assertEqual(dequant.fallback_reason, "dequant_must_be_false")
        self.assertEqual(duplicate.fallback_reason, "duplicate_eids")

    def test_all_local_false_dequant_returns_batch(self):
        span = 128
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        paths = {}
        for eid, byte in ((2, 0x11), (3, 0x22)):
            path = os.path.join(tempdir.name, f"L1-E{eid}.bin")
            with open(path, "wb") as stream:
                stream.write(bytes([byte]) * span)
            paths[eid] = path
        pool = fetch_v2._CudaDirectPool(
            max_slots=2,
            workers=1,
            span=span,
            backing_factory=fake_backing,
            synchronize_all=SyncAll(),
        )
        self.addCleanup(pool.shutdown)

        with mock.patch.object(fetch_v2, "CUDA_DIRECT_PREAD", True), \
                mock.patch.object(fetch_v2, "_raw_file_valid", return_value=True), \
                mock.patch.object(
                    fetch_v2, "_cache_path_bin",
                    side_effect=lambda _layer, eid: paths[eid],
                ), \
                mock.patch.object(fetch_v2, "_get_cuda_direct_pool", return_value=pool):
            attempt = fetch_v2.begin_cuda_direct_pread(
                1, [2, 3], dequant=False
            )

        self.assertTrue(attempt.available)
        with attempt.batch as batch:
            lease = batch.take(2)
            self.assertEqual(bytes(lease.tensor), bytes([0x11]) * span)
            lease.release_after(FakeEvent(complete=True))


class RealPinnedPreadTests(unittest.TestCase):
    def test_real_torch_pinned_tensor_receives_exact_preadv_bytes(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for pinned allocator")
        span = 4096
        payload = bytes((index * 17 + 3) & 0xFF for index in range(span))
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "expert.bin")
            with open(path, "wb") as stream:
                stream.write(payload)
            pool = fetch_v2._CudaDirectPool(
                max_slots=1, workers=1, span=span
            )
            try:
                batch = pool.start([(9, path)])
                lease = batch.take(9)
                self.assertTrue(lease.tensor.is_pinned())
                self.assertEqual(lease.tensor.numpy().tobytes(), payload)
                lease.release_after(FakeEvent(complete=True))
                batch.cleanup()
            finally:
                pool.shutdown()


if __name__ == "__main__":
    unittest.main()
