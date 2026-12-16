"""Translate between positional pose outputs, class landmarks, and CSV columns."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence


def keypoint_count_mismatch(count: int, names: Sequence[str]) -> str:
    if count == len(names):
        return ""
    return (
        f"The prediction model outputs {count} keypoints, but this project defines "
        f"{len(names)} ({', '.join(names)}). Select a model trained on this project's keypoint schema."
    )


def keypoint_column_key(name: str, idx: int) -> str:
    safe = re.sub(r"[^0-9a-zA-Z_]+", "_", (name or f"kp{idx}").strip().lower())
    return safe.strip("_") or f"kp{idx}"


def keypoint_column_keys(names: Sequence[str]) -> list[str]:
    keys: list[str] = []
    used: set[str] = set()
    for index, name in enumerate(names):
        base = keypoint_column_key(name, index)
        key = base
        suffix = 2
        while key in used:
            key = f"{base}__{suffix}"
            suffix += 1
        used.add(key)
        keys.append(key)
    return keys


def class_keypoint_columns(
    fields: Sequence[str], names: Sequence[str], class_keypoints: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, str]]:
    """Map readable CSV keys to editor labels in each class's display order."""
    recorded = [field[3:-2] for field in fields if field.startswith("kp_") and field.endswith("_x")]
    keys = keypoint_column_keys(names)
    legacy = [keypoint_column_key(name, i) for i, name in enumerate(names)]
    counts = Counter(recorded)
    # Older writers reused one dictionary key for colliding names. Both columns
    # contain the LAST slot's value. Establish its owner only for a matching
    # positional schema (locked projects may have appended landmarks since).
    if recorded == legacy[: len(recorded)]:
        by_key = dict(zip(recorded, names))
    else:
        by_key = {key: name for key, name in zip(keys, names) if counts[key] == 1}
    by_name = {name: key for key, name in by_key.items()}
    return {
        cls: {by_name[name]: name for name in selected if name in by_name}
        for cls, selected in class_keypoints.items()
    }
