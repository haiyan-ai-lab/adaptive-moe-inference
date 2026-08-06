import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import prune_shared_service_contract as contract
import verify_prune_shared_service as verifier


def _snapshot(swap_free=1000):
    return {
        "process_memory": {"values": {
            "vm_hwm_bytes": 20_000_000_000, "vm_rss_bytes": 15_000_000_000,
            "vm_swap_bytes": 0,
        }},
        "cgroup_v2_memory": {"values": {
            "current_bytes": 15_000_000_000, "peak_bytes": 21_000_000_000,
            "swap_current_bytes": 0,
        }},
        "system_memory": {"values": {"swap_free_bytes": swap_free}},
    }


def _io_delta(read_bytes=700_000_000_000):
    return {
        "process_io": {
            "counters": {
                "read_bytes": {"available": True, "delta": read_bytes},
                "rchar": {"available": True, "delta": read_bytes + 1_000_000},
            }
        }
    }


class VerifyPruneSharedServiceTest(unittest.TestCase):
    def _campaign(self, root):
        source = Path(__file__).with_name("prune_shared_service_manifest.json")
        manifest = contract.validate_manifest(json.loads(source.read_text()))
        (root / "manifest.json").write_text(json.dumps(manifest))
        guard = {
            "schema": "deltafin.guarded-prune-shared-service-preexec.v1",
            "memory_max_bytes": 96 * 1024**3,
            "memory_swap_max_bytes": 0,
            "mem_available_bytes": 80 * 1024**3,
            "checks": {"all": True},
        }
        (root / "guard.json").write_text(json.dumps(guard))
        empty = {"enabled": True, "resident_bytes": 0, "hits": 0, "admissions": 0, "misses": 0}
        full = {
            "enabled": True, "resident_bytes": verifier.REQUIRED_SHARED_BYTES,
            "entries": 402, "layers": 67, "capacity_rejections": 0, "admissions": 402,
            "misses": 402, "admission_bytes": verifier.REQUIRED_SHARED_BYTES,
            "copy_s": 4.5, "hits": 100,
        }
        current = dict(full)
        events = [
            {"event": "service_start"},
            {
                "event": "shared_prewarm_end", "shared_resident": full,
                "started_monotonic_ns": 1_000_000_000,
                "ended_monotonic_ns": 5_000_000_000,
                "runtime_io_delta": _io_delta(9_000_000_000),
            },
            {"event": "service_ready", "service_mode": "preloaded", "startup_to_ready_ns": 5_000_000_000, "config": {"moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2}, "resident_backends": {"shared_resident": full}},
        ]
        for index, request in enumerate(manifest["requests"], start=1):
            before = dict(current)
            after = dict(current)
            after["hits"] += 400
            # Resident hits still copy packed shared weights into the compute
            # staging path. copy_s therefore grows on every request even when
            # the cache is persistent and performs no new admission.
            after["copy_s"] += 1.25
            current = dict(after)
            events.append({
                "event": "request_server_end", "request_index": index,
                "phase": request["phase"],
                "input_token_ids": request["oracle"]["input_token_ids"],
                "completion_token_ids": request["oracle"]["completion_token_ids"],
                "completion_text": request["oracle"]["completion_text"],
                "finish_reason": "length", "server_total_ns": 90_000_000_000,
                "server_ttft_ns": 8_000_000_000,
                "runtime_io_before": _snapshot(1000), "runtime_io_after": _snapshot(1001),
                "runtime_io_delta": _io_delta(),
                "cuda_moe_after": {"active": True, "sync_fallbacks": 0},
                "cuda_moe_delta": {"calls": 10, "routes": 100},
                "phase_time_delta_s": {"preload_wait": 20.0},
                "resident_backends_before": {"shared_resident": before},
                "resident_backends_after": {
                    "shared_resident": after,
                    "structural_pruning": {"active_layers": verifier.EXPECTED_ACTIVE, "shared_experts_kept": 2},
                },
            })
            events.append({
                "event": "request_client_end", "request_index": index,
                "phase": request["phase"], "response_text": request["oracle"]["completion_text"],
                "finish_reason": "length",
            })
        events.append({"event": "service_end"})
        (root / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events) + "\n")

    def test_valid_persistent_campaign_promotes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._campaign(root)
            report = verifier.verify(root)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["gates"]["promote_production"])
        self.assertTrue(report["gates"]["cache_persistent_production_requests"])

    def test_warm_admission_change_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._campaign(root)
            events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            warm = next(event for event in events if event.get("event") == "request_server_end" and event.get("request_index") == 2)
            warm["resident_backends_after"]["shared_resident"]["admissions"] += 1
            (root / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events) + "\n")
            report = verifier.verify(root)
        self.assertFalse(report["valid"])
        self.assertTrue(any("admissions" in error for error in report["errors"]))

    def test_required_gpu_duty_is_attributed_to_each_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._campaign(root)
            events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            ready = next(event for event in events if event.get("event") == "service_ready")
            ready["gpu_duty_required"] = True
            samples = []
            for index in range(1, 5):
                client = next(
                    event for event in events
                    if event.get("event") == "request_client_end"
                    and event.get("request_index") == index
                )
                started = index * 100_000_000_000
                client["started_monotonic_ns"] = started
                client["ended_monotonic_ns"] = started + 90_000_000_000
                for offset in range(1, 51):
                    samples.append({
                        "event": "gpu_duty_sample",
                        "monotonic_ns": started + offset * 1_000_000_000,
                        "gpu": {
                            "sm_percent": 20 if offset % 2 else 80,
                            "power_watts": 25,
                            "temperature_c": 55,
                            "sm_clock_mhz": 2400,
                        },
                    })
            events.extend([
                {"event": "gpu_duty_sampler_start"},
                *samples,
                {"event": "gpu_duty_sampler_end", "sample_count": len(samples), "error": None},
            ])
            (root / "events.jsonl").write_text(
                "\n".join(json.dumps(event) for event in events) + "\n"
            )
            report = verifier.verify(root)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["gpu_duty"]["sample_count"], 200)
        self.assertEqual(report["requests"][0]["gpu_duty"]["sample_count"], 50)


if __name__ == "__main__":
    unittest.main()
