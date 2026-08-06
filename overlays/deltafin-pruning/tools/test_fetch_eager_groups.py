#!/usr/bin/env python3
"""CPU-only contract tests for eager grouped local expert reads."""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from unittest import mock
import concurrent.futures


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_v2  # noqa: E402


class FakeSlot:
    def __init__(self, eid):
        self.eid = eid
        self.raw = {"eid": eid}


class FakeFuture:
    def __init__(
        self, eid, events, *, running=False, error=None, before_result=None
    ):
        self.eid = eid
        self.events = events
        self.running = running
        self.error = error
        self.before_result = before_result

    def cancel(self):
        self.events.append(("cancel", self.eid))
        return not self.running

    def result(self):
        self.events.append(("wait", self.eid))
        if self.before_result is not None:
            self.before_result()
        if self.error is not None:
            raise self.error
        return None


class ReaderHarness:
    def __init__(self, future_factory=None):
        self._lock = threading.Lock()
        self._pending = {}
        self.events = []
        self.submissions = []
        self.retirements = []
        self.releases = []
        self.future_factory = future_factory or (
            lambda eid: FakeFuture(eid, self.events)
        )

    def _submit(self, layer, eids, **kwargs):
        eids = list(eids)
        self.submissions.append(
            (layer, eids, kwargs) if kwargs else (layer, eids)
        )
        return {
            eid: (FakeSlot(eid), self.future_factory(eid))
            for eid in eids
        }

    def _drain(self, jobs):
        raise AssertionError("unexpected speculative prefetch drain")

    def _retire(self, slots):
        self.retirements.append([slot.eid for slot in slots])

    def _give(self, slots):
        self.releases.append([slot.eid for slot in slots])


class EagerLayerGroupTests(unittest.TestCase):
    def test_public_begin_submits_before_iteration(self):
        harness = ReaderHarness()
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
        ):
            batch = fetch_v2.begin_layer_groups_eager(7, [9, 4], 1)

        self.assertIsNotNone(batch)
        self.assertEqual(
            harness.submissions,
            [(7, [9, 4], {"use_io_uring": True})],
        )
        self.assertEqual(harness.events, [])
        self.assertEqual(tuple(batch.eids), (9, 4))
        self.assertEqual(batch.group_size, 1)
        self.assertIs(iter(batch.iter()), batch)
        self.assertTrue(batch.close())
        self.assertFalse(batch.close())

    def test_iteration_preserves_input_order_for_supported_group_sizes(self):
        wanted = [8, 3, 11, 5, 2, 13, 1, 7]
        for group_size in (1, 2, 4, 8):
            with self.subTest(group_size=group_size):
                harness = ReaderHarness()
                with (
                    mock.patch.object(fetch_v2, "reader", return_value=harness),
                    mock.patch.object(fetch_v2, "_has_bin", return_value=True),
                ):
                    batch = fetch_v2.begin_layer_groups_eager(
                        9, wanted, group_size
                    )
                with batch:
                    groups = list(batch)

                self.assertEqual(
                    [group_ids for group_ids, _raw in groups],
                    [
                        wanted[start:start + group_size]
                        for start in range(0, len(wanted), group_size)
                    ],
                )
                self.assertEqual(
                    [list(raw) for _group_ids, raw in groups],
                    [
                        wanted[start:start + group_size]
                        for start in range(0, len(wanted), group_size)
                    ],
                )
                self.assertEqual(
                    harness.events,
                    [("wait", eid) for eid in wanted],
                )
                self.assertEqual(harness.retirements, [wanted])

    def test_read_failure_closes_batch_and_retires_slots_once(self):
        before = fetch_v2.snapshot_stats()
        harness = ReaderHarness(
            future_factory=lambda eid: FakeFuture(
                eid, harness.events, error=OSError("synthetic read failure")
            )
        )
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
            mock.patch.object(fetch_v2, "_raw_file_valid", return_value=False),
            mock.patch.object(fetch_v2, "_drop_bin") as drop_bin,
        ):
            batch = fetch_v2.begin_layer_groups_eager(3, [6, 1], 1)
            with self.assertRaises(fetch_v2.GroupReadError):
                next(batch)

        drop_bin.assert_called_once_with(3, 6)
        self.assertEqual(harness.retirements, [[6, 1]])
        self.assertFalse(batch.close())
        after = fetch_v2.snapshot_stats()
        self.assertEqual(batch.snapshot()["failures"], 1)
        self.assertEqual(
            after["grouped_eager_failures"]
            - before["grouped_eager_failures"],
            1,
        )

    def test_close_cancels_all_queued_before_draining_running(self):
        before = fetch_v2.snapshot_stats()
        harness = ReaderHarness()

        def future_factory(eid):
            if eid == 2:
                return FakeFuture(
                    eid,
                    harness.events,
                    running=True,
                    before_result=lambda: self.assertEqual(
                        harness.events[-3:],
                        [("cancel", 2), ("cancel", 3), ("cancel", 4)],
                    ),
                )
            return FakeFuture(eid, harness.events)

        harness.future_factory = future_factory
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
        ):
            batch = fetch_v2.begin_layer_groups_eager(5, [1, 2, 3, 4], 1)

        self.assertEqual(next(batch)[0], [1])
        self.assertTrue(batch.close())
        self.assertFalse(batch.close())
        self.assertEqual(
            harness.events,
            [
                ("wait", 1),
                ("cancel", 2),
                ("cancel", 3),
                ("cancel", 4),
                ("wait", 2),
            ],
        )
        self.assertEqual(harness.retirements, [[1, 2, 3, 4]])
        after = fetch_v2.snapshot_stats()
        self.assertEqual(
            after["grouped_eager_canceled"]
            - before["grouped_eager_canceled"],
            2,
        )
        self.assertEqual(
            after["grouped_eager_drained"]
            - before["grouped_eager_drained"],
            1,
        )
        self.assertEqual(
            after["grouped_eager_retired"]
            - before["grouped_eager_retired"],
            4,
        )

    def test_context_exception_closes_and_retires_once(self):
        harness = ReaderHarness()
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
        ):
            batch = fetch_v2.begin_layer_groups_eager(6, [4, 9], 1)

        with self.assertRaisesRegex(RuntimeError, "consumer failed"):
            with batch:
                next(batch)
                raise RuntimeError("consumer failed")
        self.assertEqual(harness.retirements, [[4, 9]])
        self.assertFalse(batch.close())

    def test_gate_failures_never_construct_reader_or_submit(self):
        cases = (
            ("wrong backend", "http", [1, 2], 1, True),
            ("nonpositive group", "pread", [1, 2], 0, True),
            ("duplicate ids", "pread", [1, 1], 1, True),
            ("missing raw", "pread", [1, 2], 1, False),
        )
        for label, backend, eids, group_size, all_present in cases:
            with self.subTest(label=label):
                with (
                    mock.patch.object(fetch_v2, "EXPERT_READ", backend),
                    mock.patch.object(
                        fetch_v2, "_has_bin", return_value=all_present
                    ),
                    mock.patch.object(fetch_v2, "reader") as get_reader,
                ):
                    batch = fetch_v2.begin_layer_groups_eager(
                        7, eids, group_size
                    )
                self.assertIsNone(batch)
                get_reader.assert_not_called()

    def test_old_grouped_api_remains_lazy(self):
        harness = ReaderHarness()
        harness.read_layer_groups = lambda layer, eids, group_size: (
            fetch_v2._PreadReader.read_layer_groups(
                harness, layer, eids, group_size
            )
        )
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
        ):
            groups = fetch_v2.begin_layer_groups(8, [5, 6], 1)

        self.assertEqual(harness.submissions, [])
        self.assertEqual(next(groups)[0], [5])
        self.assertEqual(harness.submissions, [(8, [5, 6])])
        groups.close()
        self.assertEqual(harness.retirements, [[5, 6]])

    def test_snapshot_stats_and_batch_telemetry_are_detached(self):
        harness = ReaderHarness(
            future_factory=lambda eid: FakeFuture(
                eid,
                harness.events,
                before_result=(lambda: time.sleep(0.001)) if eid == 1 else None,
            )
        )
        before = fetch_v2.snapshot_stats()
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
        ):
            batch = fetch_v2.begin_layer_groups_eager(10, [1, 2, 3], 1)

        next(batch)
        batch.close()
        batch_stats = batch.snapshot()
        after = fetch_v2.snapshot_stats()

        self.assertEqual(batch_stats["submitted"], 3)
        self.assertGreater(batch_stats["wait_ns"], 0)
        self.assertGreaterEqual(
            batch_stats["first_ready_ns"], batch_stats["wait_ns"]
        )
        self.assertEqual(batch_stats["canceled"], 2)
        self.assertEqual(batch_stats["drained"], 0)
        self.assertEqual(batch_stats["retired"], 3)
        self.assertEqual(batch_stats["failures"], 0)
        self.assertEqual(batch_stats["max_inflight"], 3)
        self.assertTrue(batch_stats["closed"])
        self.assertEqual(
            after["grouped_eager_batches"]
            - before["grouped_eager_batches"],
            1,
        )
        self.assertEqual(
            after["grouped_eager_submitted"]
            - before["grouped_eager_submitted"],
            3,
        )
        self.assertGreater(
            after["grouped_eager_wait_ns"]
            - before["grouped_eager_wait_ns"],
            0,
        )
        self.assertGreaterEqual(after["grouped_eager_max_inflight"], 3)

        after["grouped_eager_batches"] = -1
        self.assertNotEqual(
            fetch_v2.snapshot_stats()["grouped_eager_batches"], -1
        )

    def test_windowed_prefill_bounds_slots_and_refills_after_consume(self):
        harness = ReaderHarness()
        wanted = list(range(10))
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
        ):
            batch = fetch_v2.begin_layer_groups_windowed(
                12, wanted, group_size=2, window_groups=2
            )

        self.assertEqual(
            harness.submissions, [(12, [0, 1]), (12, [2, 3])]
        )
        groups = []
        with batch:
            for group, _raw in batch:
                groups.append(group)
                self.assertLessEqual(
                    batch.snapshot()["slot_high_water"], 4
                )
        self.assertEqual(
            groups, [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
        )
        self.assertEqual(
            harness.submissions,
            [
                (12, [0, 1]),
                (12, [2, 3]),
                (12, [4, 5]),
                (12, [6, 7]),
                (12, [8, 9]),
            ],
        )
        self.assertEqual(harness.releases, groups)
        snapshot = batch.snapshot()
        self.assertEqual(snapshot["submitted"], 10)
        self.assertEqual(snapshot["released"], 10)
        self.assertEqual(snapshot["slot_high_water"], 4)
        self.assertEqual(snapshot["window_groups"], 2)
        self.assertGreater(snapshot["first_ready_ns"], 0)
        self.assertGreaterEqual(
            snapshot["all_ready_ns"], snapshot["first_ready_ns"]
        )
        self.assertTrue(snapshot["closed"])

    def test_windowed_completion_order_yields_ready_group_first(self):
        futures = {
            eid: concurrent.futures.Future() for eid in range(4)
        }
        harness = ReaderHarness(future_factory=lambda eid: futures[eid])
        with (
            mock.patch.object(fetch_v2, "reader", return_value=harness),
            mock.patch.object(fetch_v2, "_has_bin", return_value=True),
        ):
            batch = fetch_v2.begin_layer_groups_windowed(
                4, [0, 1, 2, 3], group_size=2, window_groups=2,
                completion_order=True,
            )
        futures[2].set_result(None)
        futures[3].set_result(None)
        with batch:
            group, _raw = next(batch)
            self.assertEqual(group, [2, 3])
            futures[0].set_result(None)
            futures[1].set_result(None)
            group, _raw = next(batch)
            self.assertEqual(group, [0, 1])
            with self.assertRaises(StopIteration):
                next(batch)
        snapshot = batch.snapshot()
        self.assertTrue(snapshot["completion_order"])
        self.assertEqual(snapshot["released"], 4)


if __name__ == "__main__":
    unittest.main()
