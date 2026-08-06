#!/usr/bin/env python3
"""Kernel-backed exact tests for native small-batch expert reads."""

from __future__ import annotations

import mmap
import os
import tempfile
import unittest
import ctypes
from unittest import mock

from tools import fetch_v2


class FakeSlot:
    def __init__(self, span):
        self.mm = mmap.mmap(-1, span)

    def close(self):
        self.mm.close()


@unittest.skipUnless(
    os.path.exists(fetch_v2.PREAD_IO_URING_LIB),
    "native io_uring library has not been built",
)
class NativeIoUringTests(unittest.TestCase):
    def test_batch_reads_exact_bytes_and_handles_are_idempotent(self):
        span = 4096
        with tempfile.TemporaryDirectory() as tmp:
            payloads = [bytes([index + 1]) * span for index in range(4)]
            paths = []
            for index, payload in enumerate(payloads):
                path = os.path.join(tmp, f"expert-{index}.bin")
                with open(path, "wb") as stream:
                    stream.write(payload)
                paths.append(path)
            slots = [FakeSlot(span) for _ in paths]
            before = fetch_v2.snapshot_stats()
            try:
                with mock.patch.object(fetch_v2, "EXPERT_SPAN", span):
                    batch = fetch_v2._NativeIoUringBatch(
                        slots, paths, direct=False
                    )
                    handles = batch.handles()
                    for index, handle in enumerate(handles):
                        self.assertIs(handle.result(), slots[index])
                        self.assertTrue(handle.done())
                    self.assertIs(handles[0].result(), slots[0])
                    batch.close()
                for slot, payload in zip(slots, payloads):
                    self.assertEqual(slot.mm[:], payload)
            finally:
                for slot in slots:
                    slot.close()
            after = fetch_v2.snapshot_stats()
            self.assertEqual(
                after["pread_io_uring_batches"]
                - before["pread_io_uring_batches"],
                1,
            )
            self.assertEqual(
                after["pread_io_uring_completions"]
                - before["pread_io_uring_completions"],
                4,
            )
            self.assertEqual(
                after["pread_io_uring_failures"]
                - before["pread_io_uring_failures"],
                0,
            )

    def test_reader_selects_native_only_at_bounded_job_count(self):
        reader = object.__new__(fetch_v2._PreadReader)
        small_slots = [FakeSlot(4096) for _ in range(2)]
        try:
            with (
                mock.patch.object(fetch_v2, "PREAD_IO_URING", True),
                mock.patch.object(fetch_v2, "PREAD_IO_URING_MAX_JOBS", 2),
                mock.patch.object(reader, "_take", return_value=small_slots),
                mock.patch.object(fetch_v2, "_cache_path_bin") as path,
                mock.patch.object(fetch_v2, "_NativeIoUringBatch") as native,
            ):
                native.return_value.handles.return_value = [object(), object()]
                jobs = reader._submit(7, [3, 4], use_io_uring=True)
            self.assertEqual(list(jobs), [3, 4])
            native.assert_called_once()
            self.assertEqual(path.call_count, 2)
        finally:
            for slot in small_slots:
                slot.close()

    def test_persistent_context_reuses_registered_buffers_exactly(self):
        span = 4096
        count = 4
        lib = fetch_v2._load_io_uring_lib()
        error = ctypes.create_string_buffer(512)
        context = lib.k3_uring_persistent_create(
            count, span, error, len(error)
        )
        self.assertTrue(context, error.value)
        try:
            buffers = []
            for index in range(count):
                address = lib.k3_uring_persistent_buffer(context, index)
                self.assertTrue(address)
                buffers.append(
                    (ctypes.c_ubyte * span).from_address(address)
                )
            with tempfile.TemporaryDirectory() as tmp:
                for rep in range(2):
                    payloads = [
                        bytes([rep * count + index + 1]) * span
                        for index in range(count)
                    ]
                    paths = []
                    for index, payload in enumerate(payloads):
                        path = os.path.join(tmp, f"r{rep}-{index}.bin")
                        with open(path, "wb") as stream:
                            stream.write(payload)
                        paths.append(os.fsencode(path))
                    path_array = (ctypes.c_char_p * count)(*paths)
                    error.value = b""
                    self.assertEqual(
                        lib.k3_uring_persistent_submit(
                            context, path_array, count, 0,
                            error, len(error),
                        ),
                        0,
                        error.value,
                    )
                    for index in range(count):
                        self.assertEqual(
                            lib.k3_uring_persistent_wait_index(
                                context, index, error, len(error)
                            ),
                            0,
                            error.value,
                        )
                    self.assertEqual(
                        lib.k3_uring_persistent_finish(
                            context, error, len(error)
                        ),
                        0,
                        error.value,
                    )
                    for buffer, payload in zip(buffers, payloads):
                        self.assertEqual(bytes(buffer), payload)
        finally:
            lib.k3_uring_persistent_destroy(context)


if __name__ == "__main__":
    unittest.main()
