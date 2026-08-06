from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import gpu_duty_telemetry as subject


class GpuDutyTelemetryTest(unittest.TestCase):
    def test_parse_csv(self):
        sample = subject.parse_nvidia_smi_csv("0, 32, 23.34, 56, 2437")
        self.assertEqual(sample["gpu_index"], 0)
        self.assertEqual(sample["sm_percent"], 32.0)
        self.assertEqual(sample["power_watts"], 23.34)

    def test_summary_reports_feed_duty(self):
        samples = [
            {"sm_percent": 10, "power_watts": 20, "temperature_c": 50, "sm_clock_mhz": 2400},
            {"sm_percent": 20, "power_watts": 22, "temperature_c": 52, "sm_clock_mhz": 2420},
            {"sm_percent": 80, "power_watts": 30, "temperature_c": 55, "sm_clock_mhz": 2440},
            {"sm_percent": 90, "power_watts": 32, "temperature_c": 56, "sm_clock_mhz": 2460},
        ]
        summary = subject.summarize_samples(samples)
        self.assertEqual(summary["sample_count"], 4)
        self.assertEqual(summary["sm_below_25_count"], 2)
        self.assertEqual(summary["sm_at_least_80_count"], 2)
        self.assertAlmostEqual(summary["sm_avg_percent"], 50.0)
        self.assertAlmostEqual(summary["power_avg_watts"], 26.0)

    def test_unavailable_field_fails(self):
        with self.assertRaises(subject.GpuDutyError):
            subject.parse_nvidia_smi_csv("0, N/A, 20, 50, 2400")


if __name__ == "__main__":
    unittest.main()
