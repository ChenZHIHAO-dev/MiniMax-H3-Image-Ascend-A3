import contextlib
import gc
import io
import os
import unittest
import weakref
from unittest.mock import patch

from scripts.diagnose import h3_mem_resident as resident
from test_h3_te_early import Parameter, Block, TORCH


class Matrix(Parameter):
    def __init__(self, pointer=0x100000, storage=1):
        super().__init__(storage=storage)
        self.pointer = pointer

    def data_ptr(self):
        return self.pointer


def maps(start='100000', end='200000', anon=1024):
    return f'''{start}-{end} rw-p 00000000 00:00 0 /private/name
Size: 1024 kB
Rss: {anon} kB
Anonymous: {anon} kB
AnonHugePages: 512 kB
Swap: 2 kB
VmFlags: rd wr
'''


class ResidentTests(unittest.TestCase):
    def setUp(self):
        resident._RANGES.clear()
        self.env = patch.dict(os.environ, {'H3_MEM_RESIDENT': '1'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def call(self, stage, params=(), inventory=None, text=None):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            report = resident.diagnose(0, stage, [Block(*params)],
                torch_module=TORCH, all_tensors=params if inventory is None else inventory,
                smaps_text=maps() if text is None else text)
        return report, output.getvalue()

    def test_off(self):
        with patch.dict(os.environ, {'H3_MEM_RESIDENT': '0'}):
            self.assertIsNone(resident.diagnose(0, 'before-checkpoint'))

    def test_capture_then_historical_partial_and_unmapped(self):
        report, output = self.call('before-checkpoint', [Matrix()])
        self.assertEqual(report['original_bytes_union'], 1048576)
        self.assertEqual(report['mapped_coverage_ratio'], 1)
        self.assertNotIn('1048576-2097152', output)
        self.assertNotIn('/private', output)
        report, _ = self.call('after-checkpoint', text=maps(end='180000', anon=256))
        self.assertEqual(report['mapped_coverage_ratio'], .5)
        self.assertEqual(report['intersecting_vma_totals']['Anonymous'], 262144)
        report, _ = self.call('before-gc', text=maps(start='300000', end='400000'))
        self.assertEqual(report['mapped_coverage_ratio'], 0)
        self.assertEqual(report['ownership'], 'historical_address_overlap_only')
        report, _ = self.call('after-gc')
        self.assertEqual(report['mapped_coverage_ratio'], 1)
        self.assertEqual(report['ownership'], 'historical_address_overlap_only')

    def test_alias_duplicate_and_overlap_dedup(self):
        p = Matrix()
        report, _ = self.call('before-checkpoint', [p, p], inventory=[p, p])
        self.assertEqual(report['original_interval_count'], 0)
        self.assertEqual(report['capture_duplicate_references'], 1)
        p, q = Matrix(), Matrix(storage=2)
        report, _ = self.call('before-checkpoint', [p], inventory=[p, Matrix()])
        self.assertEqual(report['original_interval_count'], 0)
        report, _ = self.call('before-checkpoint', [p, q])
        self.assertEqual(report['original_bytes_union'], 1048576)
        self.assertEqual(report['intersecting_vma_count'], 1)

    def test_no_tensor_retention(self):
        p = Matrix()
        reference = weakref.ref(p)
        self.call('before-checkpoint', [p])
        del p
        gc.collect()
        self.assertIsNone(reference())
        self.assertTrue(all(isinstance(n, int) for span in resident._RANGES[0] for n in span))

    def test_missing_capture_and_unsupported(self):
        report, _ = self.call('after-gc')
        self.assertEqual(report['error_type'], 'ValueError')
        p = Matrix()
        p.dtype = 'fp32'
        report, _ = self.call('before-checkpoint', [p])
        self.assertEqual(report['capture_skipped'], 1)


if __name__ == '__main__':
    unittest.main()
