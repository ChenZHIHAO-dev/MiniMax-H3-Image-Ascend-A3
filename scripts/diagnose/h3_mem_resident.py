"""Historical address-range observation only; never asserts current ownership."""
import json
import os
from pathlib import Path

from .h3_te_early import resident_matrices
from .h3_mem_owner import parse_smaps, _union_bytes

_RANGES = {}
_FIELDS = ("Size", "Anonymous", "AnonHugePages", "Rss", "Swap")


def diagnose(rank, stage, resident=None, *, torch_module=None, all_tensors=None,
             smaps_text=None, min_bytes=1024 * 1024):
    if os.environ.get("H3_MEM_RESIDENT", "0") != "1":
        return None
    report = {"event": "H3_MEM_RESIDENT", "rank": rank, "stage": stage,
              "unit": "bytes", "ownership": "historical_address_overlap_only"}
    try:
        if stage not in ("before-checkpoint", "after-checkpoint", "before-gc", "after-gc"):
            raise ValueError("unknown stage")
        if stage == "before-checkpoint":
            _RANGES.pop(rank, None)
            if min_bytes <= 0 or torch_module is None or all_tensors is None:
                raise ValueError("explicit torch and complete tensor inventory required")
            selected, skipped, duplicates = resident_matrices(
                resident, all_tensors, torch_module, min_bytes)
            ranges = set()
            for tensor in selected:
                start = int(tensor.data_ptr())
                if start <= 0:
                    raise ValueError("invalid data pointer")
                ranges.add((start, start + tensor.numel() * tensor.element_size()))
            _RANGES[rank] = tuple(sorted(ranges))
            report.update(capture_skipped=skipped, capture_duplicate_references=duplicates)
        if rank not in _RANGES:
            raise ValueError("missing original capture")
        ranges = _RANGES[rank]
        maps = parse_smaps(smaps_text if smaps_text is not None else Path("/proc/self/smaps").read_text())
        intersections = []
        matched = []
        for mapping in maps:
            hit = False
            for start, end in ranges:
                lo, hi = max(start, mapping["start"]), min(end, mapping["end"])
                if lo < hi:
                    intersections.append((lo, hi))
                    hit = True
            if hit:
                matched.append(mapping)
        original = _union_bytes(ranges)
        covered = _union_bytes(intersections)
        report.update(original_interval_count=len(ranges), original_bytes_union=original,
                      currently_mapped_bytes_union=covered,
                      mapped_coverage_ratio=covered / original if original else None,
                      intersecting_vma_count=len(matched),
                      intersecting_vma_totals={field: sum(m[field] for m in matched) for field in _FIELDS},
                      largest_intersecting_vma_anonymous_bytes=max((m["Anonymous"] for m in matched), default=0),
                      accounting="whole_intersecting_vmas_not_range_attributed")
    except Exception as error:
        report["error_type"] = type(error).__name__
    print(json.dumps(report, separators=(",", ":"), sort_keys=True), flush=True)
    return report
