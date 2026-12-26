import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from labs.common import DeviceContext, paired_order, power_snapshot, select_device, write_results
from labs.adaln_folding.__main__ import checked_step


class CommonTests(unittest.TestCase):
    def test_balanced_drift_order(self):
        self.assertEqual(list(paired_order(2)),
                         [(0, a) for a in "ABBA"] + [(1, a) for a in "BAAB"])
        with self.assertRaises(ValueError):
            list(paired_order(0))

    def test_cpu_timer_executes_every_iteration(self):
        calls = []
        row = DeviceContext("cpu", "cpu").measure(lambda: calls.append(1), 3)
        self.assertEqual(len(calls), 3)
        self.assertGreaterEqual(row["wall_ms"], 0)
        self.assertIsNone(row["device_ms"])
        self.assertEqual(DeviceContext("cpu", "cpu").telemetry()["power_status"],
                         "unsupported_requires_vendor_sampler")

    def test_missing_explicit_accelerator_fails(self):
        with patch("labs.common.runtime.importlib.import_module", side_effect=ImportError):
            self.assertEqual(select_device("auto").name, "cpu")
            with self.assertRaises(RuntimeError):
                select_device("npu")
            with self.assertRaises(RuntimeError):
                select_device("cuda")

    def test_output_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            write_results(out, {"selected_device": "cpu"}, [{"wall_ms": 1.5}])
            self.assertEqual(json.loads((out / "results.json").read_text())["samples"],
                             [{"wall_ms": 1.5}])
            with self.assertRaises(FileExistsError):
                write_results(out, {}, [])
            with self.assertRaises(ValueError):
                write_results(Path(directory) / "bad", {}, [{"wall_ms": float("nan")}])

    def test_power_sampling_is_explicit(self):
        self.assertEqual(power_snapshot("cpu")["status"], "unsupported")
        with patch("labs.common.runtime.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(power_snapshot("npu")["status"], "unavailable")

    def test_step_contract(self):
        self.assertEqual(checked_step(5, 6), 5)
        for step in (-1, 6, 99, True, 1.5):
            with self.assertRaises(ValueError):
                checked_step(step, 6)


if __name__ == "__main__":
    unittest.main()
