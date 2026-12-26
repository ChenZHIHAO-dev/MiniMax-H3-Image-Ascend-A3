import contextlib
import gc
import io
import os
import unittest
import weakref
from unittest.mock import patch

from scripts.diagnose import h3_mem_owner as owner


class Flat:
    def __init__(self, pointer, length):
        self.pointer, self.length = pointer, length

    def data_ptr(self):
        return self.pointer

    def numel(self):
        return self.length

    def element_size(self):
        return 1


def smaps(rss=8):
    return f'''1000-3000 rw-p 00000000 00:00 0
Size: 8 kB
Rss: {rss} kB
Anonymous: {rss} kB
AnonHugePages: 0 kB
Swap: 1 kB
Locked: 2 kB
VmFlags: rd wr mr mw ac
3000-4000 rw-p 00000000 00:00 0 /private/path
Size: 4 kB
Rss: 4 kB
Anonymous: 0 kB
VmFlags: rd wr
'''


class OwnerTests(unittest.TestCase):
    def setUp(self):
        owner._PREVIOUS.clear()

    def run_report(self, prebound, text=None):
        stream = io.StringIO()
        with patch.dict(os.environ, {"H3_MEM_OWNER": "1"}), contextlib.redirect_stdout(stream):
            report = owner.diagnose(0, "after-gc", prebound, smaps_text=text or smaps())
        return report, stream.getvalue()

    def test_default_off(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(owner.diagnose(0, "off", {1: (object(), 0)}))

    def test_duplicate_and_overlapping_storage(self):
        flat = Flat(0x1100, 100)
        report, output = self.run_report({1: (flat, 0), 2: (flat, 3),
                                         3: (Flat(0x1150, 100), 0)})
        self.assertEqual(report["buffer_bytes_union"], 180)
        self.assertEqual(report["unique_buffer_intervals"], 2)
        self.assertEqual(report["intersecting_vma_totals"]["Rss"], 8192)
        self.assertEqual(report["intersecting_vma_totals"]["Locked"], 2048)
        self.assertNotIn("/private", output)
        self.assertNotIn("4352", output)
        self.assertNotIn("start", output)

    def test_cross_mapping_and_unmapped(self):
        report, _ = self.run_report({1: (Flat(0x2f00, 0x200), 0),
                                     2: (Flat(0x3f00, 0x200), 0),
                                     3: (Flat(0x5000, 10), 0)})
        self.assertEqual(report["fully_mapped_buffers"], 1)
        self.assertEqual(report["partially_mapped_buffers"], 1)
        self.assertEqual(report["unmapped_buffers"], 1)
        self.assertEqual(report["intersecting_vma_count"], 2)

    def test_delta_and_no_tensor_retention(self):
        flat = Flat(0x1100, 20)
        ref = weakref.ref(flat)
        self.run_report({1: (flat, 0)})
        del flat
        gc.collect()
        self.assertIsNone(ref())
        report, _ = self.run_report({}, smaps(4))
        self.assertEqual(report["same_vma_delta"]["Rss"], -4096)
        self.assertEqual(report["same_vma_count"], 2)

    def test_bad_tensor_and_counter(self):
        report, _ = self.run_report({1: (object(), 0)})
        self.assertEqual(report["buffer_errors"], 1)
        report, output = self.run_report({}, smaps().replace("Rss: 8 kB", "Rss: bad kB"))
        self.assertEqual(report["error_type"], "ValueError")
        self.assertNotIn("bad kB", output)


if __name__ == "__main__":
    unittest.main()
