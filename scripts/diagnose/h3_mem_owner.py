"""Opt-in CPU-only smaps ownership diagnostics; never retain tensor objects."""
import json
import os
import re
from pathlib import Path

_HEADER = re.compile(r"^([0-9a-fA-F]+)-([0-9a-fA-F]+)\s+\S+\s+\S+\s+\S+\s+\d+(?:\s+(.*))?$")
_FIELDS = ("Size", "Rss", "Anonymous", "AnonHugePages", "Swap", "Locked",
           "Private_Dirty", "Pss")
_PREVIOUS = {}


def parse_smaps(text):
    mappings = []
    current = None
    for line in text.splitlines():
        match = _HEADER.match(line)
        if match:
            current = {"start": int(match[1], 16), "end": int(match[2], 16),
                       "anonymous_path": not (match[3] or "").startswith("/"),
                       "flags": (), **{field: 0 for field in _FIELDS}}
            mappings.append(current)
        elif current is not None and ":" in line:
            name, value = line.split(":", 1)
            parts = value.split()
            if name in _FIELDS:
                if len(parts) != 2 or parts[1] != "kB" or int(parts[0]) < 0:
                    raise ValueError("invalid smaps counter")
                current[name] = int(parts[0]) * 1024
            elif name == "VmFlags":
                current["flags"] = tuple(sorted(set(parts)))
    return mappings


def _union_bytes(ranges):
    total = 0
    previous_end = None
    for start, end in sorted(ranges):
        if previous_end is None or start > previous_end:
            total += end - start
        elif end > previous_end:
            total += end - previous_end
        previous_end = max(previous_end or end, end)
    return total


def diagnose(rank, stage, prebound, *, smaps_text=None):
    """Match full flat-buffer intervals, not their target views; emit no addresses."""
    if os.environ.get("H3_MEM_OWNER", "0") != "1":
        return None
    report = {"event": "H3_MEM_OWNER", "rank": rank, "stage": stage,
              "unit": "bytes"}
    try:
        maps = parse_smaps(smaps_text if smaps_text is not None else
                           Path("/proc/self/smaps").read_text())
        ranges = set()
        errors = 0
        # _PREBOUND values are (flat, element offset). Only scalar metadata escapes.
        for entry in prebound.values():
            try:
                flat = entry[0]
                start = int(flat.data_ptr())
                length = int(flat.numel()) * int(flat.element_size())
                if start <= 0 or length <= 0:
                    raise ValueError("empty buffer")
                ranges.add((start, start + length))
            except Exception:
                errors += 1
        owned_indices = set()
        full = partial = 0
        covered = []
        for start, end in ranges:
            intersections = []
            for index, mapping in enumerate(maps):
                lo, hi = max(start, mapping["start"]), min(end, mapping["end"])
                if lo < hi:
                    owned_indices.add(index)
                    intersections.append((lo, hi))
                    covered.append((lo, hi))
            if _union_bytes(intersections) == end - start:
                full += 1
            elif intersections:
                partial += 1
        owned = [maps[index] for index in sorted(owned_indices)]
        unowned_large = [mapping for index, mapping in enumerate(maps)
                         if index not in owned_indices and mapping["anonymous_path"]
                         and mapping["Anonymous"] >= 250000 * 1024]
        # RSS is per entire VMA; never pretend it belongs solely to the tensor.
        current = {(m["start"], m["end"]): {key: m[key] for key in _FIELDS}
                   for m in maps}
        previous = _PREVIOUS.get(rank, {})
        common = current.keys() & previous.keys()
        report.update({
            "unique_buffer_intervals": len(ranges), "buffer_errors": errors,
            "buffer_bytes_union": _union_bytes(ranges),
            "mapped_buffer_bytes_union": _union_bytes(covered),
            "fully_mapped_buffers": full, "partially_mapped_buffers": partial,
            "unmapped_buffers": len(ranges) - full - partial,
            "intersecting_vma_count": len(owned),
            "intersecting_vma_totals": {key: sum(m[key] for m in owned) for key in _FIELDS},
            "unowned_large_anon_vma_count": len(unowned_large),
            "unowned_large_anon_vma_totals": {
                key: sum(m[key] for m in unowned_large) for key in _FIELDS},
            "anonymous_path_vma_totals": {
                key: sum(m[key] for m in maps if m["anonymous_path"]) for key in _FIELDS},
            "intersecting_vma_flags": {
                flag: sum(flag in m["flags"] for m in owned)
                for flag in sorted({flag for m in owned for flag in m["flags"]})},
            "same_vma_count": len(common),
            "same_vma_delta": {key: sum(current[span][key] - previous[span][key]
                                          for span in common) for key in _FIELDS},
            "new_vma_count": len(current.keys() - previous.keys()),
            "removed_vma_count": len(previous.keys() - current.keys()),
            "has_previous": rank in _PREVIOUS,
        })
        _PREVIOUS[rank] = current
    except Exception as error:
        # Exception strings can contain paths/addresses; emit class only.
        report["error_type"] = type(error).__name__
    print(json.dumps(report, sort_keys=True), flush=True)
    return report
