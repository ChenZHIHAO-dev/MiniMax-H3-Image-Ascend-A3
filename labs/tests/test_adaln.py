import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from labs.adaln_folding.__main__ import parser, reorder, run


@unittest.skipIf(torch is None, "CPU PyTorch is not installed")
class AdaLNTests(unittest.TestCase):
    def test_layout_reference(self):
        value = torch.arange(24).view(2, 12)
        actual = reorder(value, 2, 3, 2)
        expected = torch.tensor([[0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11],
                                 [12, 13, 18, 19, 14, 15, 20, 21, 16, 17, 22, 23]])
        self.assertTrue(torch.equal(actual, expected))

    def test_cpu_projection_catalog_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parser().parse_args(["--device", "cpu", "--output", str(Path(directory) / "run"),
                                        "--hidden", "2", "--dim", "3", "--samples", "2"])
            result = run(args)
            self.assertEqual(result["selected_device"], "cpu")
            self.assertTrue(all(row["max_abs"] < 1e-6 for row in result["checks"]))
            self.assertEqual(result["rejected_off_catalog"], [-1, 6, 99])
            self.assertEqual(result["theoretical_table_bytes"], 6 * 2 * 3 * 6 * 4)
