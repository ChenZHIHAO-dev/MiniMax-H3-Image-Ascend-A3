"""Opt-in pre-load migration; no NPU imports or device work at import time.

Caller must supply every registered parameter AND buffer, without deduplication,
including the ring and non-block state. Construction must retain no unregistered
storage aliases. Call outside optional prebind exception handlers, before loading.
"""
import os
from collections import Counter


def early_resident_to_device(resident, device, rank, *, all_tensors,
                             set_tensor_storage, torch_module,
                             min_bytes=1024 * 1024):
    """Keep parameter objects/loaders intact; propagate allocation/copy errors.

    Only registered storage ownership is checkable here. Unknown storage/layout
    inspection errors abort rather than partially guessing ownership. The caller
    must abort model loading after any exception; migration is not transactional.
    """
    if os.environ.get('H3_TE_EARLY_DEVICE', '0') != '1':
        return {'weights': 0, 'bytes': 0, 'skipped': 0}
    torch = torch_module
    device = torch.device(device)
    if device.type != 'npu':
        raise ValueError('H3_TE_EARLY_DEVICE requires the current rank NPU device')
    if device.index is None:
        raise ValueError('pass an explicit rank-local NPU device index')
    if min_bytes <= 0:
        raise ValueError('min_bytes must be positive')
    selected, skipped, _ = resident_matrices(resident, all_tensors, torch, min_bytes)
    planned = sum(t.numel() * t.element_size() for t in selected)
    print(f'H3_TE_EARLY_DEVICE PLAN rank={rank} resident={len(resident)} '
          f'weights={len(selected)} skipped={skipped} bytes={planned} '
          f'gib={planned / 2**30:.3f} device={device}', flush=True)
    moved = 0
    with torch.no_grad():
        for tensor in selected:
            # Preserve initialization for partial/fused loader writes. No empty().
            value = tensor.to(device=device, non_blocking=False)
            if (value.device != device or value.dtype != tensor.dtype
                    or value.shape != tensor.shape):
                raise RuntimeError('early TE copy changed device/dtype/shape')
            set_tensor_storage(tensor, value)
            moved += tensor.numel() * tensor.element_size()
            del value
    print(f'H3_TE_EARLY_DEVICE DONE rank={rank} weights={len(selected)} '
          f'bytes={moved} gib={moved / 2**30:.3f}', flush=True)
    return {'weights': len(selected), 'bytes': moved, 'skipped': skipped}


def resident_matrices(resident, all_tensors, torch, min_bytes):
    inventory = list(all_tensors)

    def storage_key(tensor):
        if (tensor.device.type != 'cpu' or tensor.layout != torch.strided
                or hasattr(tensor, 'to_local')):
            return None
        return tensor.untyped_storage()._cdata

    owners = Counter(storage_key(tensor) for tensor in inventory)
    ids = Counter(id(tensor) for tensor in inventory)
    selected = []
    seen = set()
    skipped = duplicates = 0
    for block in resident:
        for _, tensor in block.named_parameters(recurse=True, remove_duplicate=False):
            if id(tensor) in seen:
                duplicates += 1
                continue
            seen.add(id(tensor))
            size = tensor.numel() * tensor.element_size()
            key = storage_key(tensor)
            if (not isinstance(tensor, torch.nn.Parameter)
                    or key is None or tensor.dtype != torch.bfloat16
                    or tensor.ndim != 2 or size < min_bytes
                    or tensor._base is not None or tensor.storage_offset() != 0
                    or not tensor.is_contiguous()
                    or tensor.untyped_storage().nbytes() != size
                    or owners[key] != 1 or ids[id(tensor)] != 1):
                skipped += 1
                continue
            selected.append(tensor)
    return selected, skipped, duplicates
