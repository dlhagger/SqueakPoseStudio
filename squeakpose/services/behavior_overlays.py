"""Read saved inference overlays by source frame without retaining all detections."""

from __future__ import annotations

import csv
import os
from array import array
from bisect import bisect_left
from dataclasses import dataclass

from squeakpose.services.analysis import project_analysis_inputs
from squeakpose.services.inference_review import overlay_from_inference_row

LAYERS = ("keypoints", "segmentation")


def discover_overlay_sources(project_root, video_path):
    return {
        layer: next(
            (
                item
                for item in project_analysis_inputs(project_root, layer, video_path=video_path)
                if item.csv_path
            ),
            None,
        )
        for layer in LAYERS
    }


def _lines(handle):
    # Binary offsets remain seekable even with UTF-8 and quoted multiline CSV cells.
    while line := handle.readline():
        yield line.decode("utf-8-sig" if handle.tell() == len(line) else "utf-8")


def _signature(path):
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns


@dataclass
class InferenceOverlayIndex:
    path: str
    layer: str
    columns: list[str]
    frame_column: str
    frames: array
    offsets: array
    signature: tuple[int, int]

    def overlays(self, frame):
        if _signature(self.path) != self.signature:
            raise ValueError("Inference output changed. Reopen the video to reload overlays.")
        position = bisect_left(self.frames, frame)
        if position == len(self.frames) or self.frames[position] != frame:
            return ()
        result = []
        with open(self.path, "rb") as handle:
            handle.seek(self.offsets[position])
            reader = csv.DictReader(_lines(handle), fieldnames=self.columns)
            for row in reader:
                if int(row[self.frame_column]) != frame:
                    break
                detection = row.get("detection_index", row.get("det", ""))
                if detection and int(detection) < 0:
                    continue
                overlay = overlay_from_inference_row(row, self.layer)
                if overlay.bbox or overlay.mask_polygon or overlay.keypoints:
                    result.append(overlay)
        return tuple(result)


def index_overlay_csv(path, layer, frame_count, *, canceled=lambda: False, progress=lambda _: None):
    """Build a compact, in-memory byte-offset index on a background thread."""
    signature = _signature(path)
    frames, offsets = array("q"), array("Q")
    with open(path, "rb") as handle:
        reader = csv.reader(_lines(handle))
        columns = next(reader, [])
        frame_column = "frame_index" if "frame_index" in columns else "frame"
        if frame_column not in columns:
            raise ValueError("Inference CSV has no source frame column.")
        column = columns.index(frame_column)
        rows = 0
        while True:
            if canceled():
                raise InterruptedError()
            offset = handle.tell()
            values = next(reader, None)
            if values is None:
                break
            if not values:
                continue
            if len(values) != len(columns):
                raise ValueError("Inference CSV contains an incomplete row.")
            frame = int(values[column])
            if not 0 <= frame < frame_count:
                raise ValueError("Inference frame numbers do not fit this video.")
            if frames and frame < frames[-1]:
                raise ValueError("Inference CSV must be ordered by source frame.")
            if not frames or frame != frames[-1]:
                frames.append(frame)
                offsets.append(offset)
            rows += 1
            if rows % 10000 == 0:
                progress(
                    f"Loading {layer} overlays… {100 * handle.tell() // max(1, signature[0])}%"
                )
    if _signature(path) != signature:
        raise ValueError("Inference output changed while loading. Reopen the video.")
    return InferenceOverlayIndex(path, layer, columns, frame_column, frames, offsets, signature)
