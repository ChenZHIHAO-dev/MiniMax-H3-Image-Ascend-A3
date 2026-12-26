"""CPU-only ownership/lifecycle mocks; not a device or loader correctness test."""
import contextlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from scripts.diagnose.h3_te_early import early_resident_to_device


class Device:
    def __init__(self, value):
        text = str(value)
        self.type, _, index = text.partition(':')
        self.index = int(index) if index else None

    def __str__(self):
        return self.type + (f':{self.index}' if self.index is not None else '')

    def __eq__(self, other):
        return str(self) == str(other)


class Parameter:
    def __init__(self, storage=1, size=1024 * 1024):
        self.device = Device('cpu')
        self.dtype, self.layout = 'bf16', 'strided'
        self.ndim, self.shape = 2, (size // 4, 2)
        self._base = None
        self.offset, self.contiguous, self.size = 0, True, size
        self.storage = SimpleNamespace(_cdata=storage, nbytes=lambda: size)
        self.weight_loader = object()
        self.values = [3, 5, 8]
        self.fail = False

    def numel(self): return self.size // 2
    def element_size(self): return 2
    def storage_offset(self): return self.offset
    def is_contiguous(self): return self.contiguous
    def untyped_storage(self): return self.storage

    def to(self, *, device, non_blocking):
        assert non_blocking is False
        if self.fail:
            raise RuntimeError('copy failed')
        return SimpleNamespace(device=device, dtype=self.dtype,
                               shape=self.shape, values=list(self.values))


class Block:
    def __init__(self, *params): self.params = params
    def named_parameters(self, **kwargs):
        assert kwargs == {'recurse': True, 'remove_duplicate': False}
        return [(str(i), p) for i, p in enumerate(self.params)]


TORCH = SimpleNamespace(device=Device, strided='strided', bfloat16='bf16',
                        nn=SimpleNamespace(Parameter=Parameter), no_grad=contextlib.nullcontext)


class EarlyTests(unittest.TestCase):
    def call(self, params, inventory=None, device='npu:1', setter=None):
        def set_storage(target, value):
            target.device = value.device
            target.values = value.values
        return early_resident_to_device([Block(*params)], device, 1,
                    all_tensors=params if inventory is None else inventory,
                    set_tensor_storage=setter or set_storage, torch_module=TORCH)

    def setUp(self):
        self.env = patch.dict(os.environ, {'H3_TE_EARLY_DEVICE': '1'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_default_off(self):
        with patch.dict(os.environ, {'H3_TE_EARLY_DEVICE': '0'}):
            self.assertEqual(self.call([Parameter()], device='cpu')['weights'], 0)

    def test_identity_loader_values_and_partial_load(self):
        p = Parameter()
        identity, loader = id(p), p.weight_loader
        self.assertEqual(self.call([p])['bytes'], 1024 * 1024)
        self.assertEqual(id(p), identity)
        self.assertIs(p.weight_loader, loader)
        self.assertEqual(p.values, [3, 5, 8])
        p.values[0] = 99  # Simulate a fused loader's partial in-place write.
        self.assertEqual(p.values, [99, 5, 8])
        self.assertEqual(self.call([p])['weights'], 0)

    def test_alias_in_ring_or_buffer(self):
        p, alias = Parameter(), Parameter()
        self.assertEqual(self.call([p], [p, alias])['weights'], 0)

    def test_tied_parameter(self):
        p = Parameter()
        self.assertEqual(self.call([p], [p, p])['weights'], 0)

    def test_missing_inventory(self):
        self.assertEqual(self.call([Parameter()], [])['weights'], 0)

    def test_unsupported_paths(self):
        for attribute, value in [('dtype', 'fp32'), ('ndim', 1),
                                 ('_base', object()), ('offset', 1),
                                 ('contiguous', False), ('layout', 'sparse')]:
            with self.subTest(attribute=attribute):
                p = Parameter()
                setattr(p, attribute, value)
                self.assertEqual(self.call([p])['weights'], 0)
        self.assertEqual(self.call([Parameter(size=128)])['weights'], 0)

    def test_oversized_storage(self):
        p = Parameter()
        p.storage.nbytes = lambda: 2 * p.size
        self.assertEqual(self.call([p])['weights'], 0)

    def test_dtensor_skip(self):
        p = Parameter()
        p.to_local = lambda: p
        self.assertEqual(self.call([p])['weights'], 0)

    def test_copy_and_setter_errors_propagate(self):
        p = Parameter()
        p.fail = True
        with self.assertRaisesRegex(RuntimeError, 'copy failed'):
            self.call([p])
        def fail(*args): raise RuntimeError('setter failed')
        with self.assertRaisesRegex(RuntimeError, 'setter failed'):
            self.call([Parameter()], setter=fail)

    def test_invalid_device(self):
        for device in ['cpu', 'npu']:
            with self.assertRaises(ValueError): self.call([Parameter()], device=device)


if __name__ == '__main__':
    unittest.main()
