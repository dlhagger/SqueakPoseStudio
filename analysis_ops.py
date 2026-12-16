"""Reusable analysis workflow for SqueakPose inference CSV outputs."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from squeakpose.core import commit_staged_paths, remove_path, staging_path_for
from squeakpose.project.layers import LAYER_KEYPOINTS, LAYER_SEGMENTATION, normalize_layer_id
from squeakpose.services.analysis import DEFAULT_ONE_EURO_BETA, DEFAULT_ONE_EURO_MIN_CUTOFF
from squeakpose.services.analysis_errors import AnalysisError
from squeakpose.services.analysis_subjects import read_analysis_csv, select_pose_columns
from squeakpose.services.cancellation import OperationCanceled, raise_if_canceled

ProgressCallback = Optional[Callable[[int, int, str], None]]

ANALYSIS_GENERATED_FILES = (
    "analysis.csv",
    "analysis_features.csv",
    "segmentation_detections.csv",
    "analysis_summary.json",
    "summary.json",
    "analysis_manifest.json",
    "annotated_output.mp4",
    "annotated_video.mp4",
    "roi_summary.csv",
    "roi_transition_matrix.csv",
    "roi_time_seconds.png",
    "roi_transition_matrix.png",
)
ANALYSIS_GENERATED_DIRECTORIES = (
    "plots",
    "tables",
    "clustering",
    "cluster_clips",
    "classes",
)


def prepare_analysis_output_dir(
    output_dir: Path,
    *,
    generated_files: tuple[str, ...],
    generated_directories: tuple[str, ...],
) -> None:
    """Clear only app-owned artifacts before rebuilding a stable analysis folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in (*generated_files, *generated_directories):
        if not name or Path(name).name != name:
            raise AnalysisError(f"Unsafe generated analysis artifact name: {name!r}")
        remove_path(str(output_dir / name))


class AnalysisOutputTransaction:
    """Build an analysis in a sibling directory and publish it on success.

    Existing entries that are not owned by the application are copied into the
    staged directory. Publishing can therefore replace the complete output
    directory atomically without discarding user-created files.
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        generated_files: tuple[str, ...] = ANALYSIS_GENERATED_FILES,
        generated_directories: tuple[str, ...] = ANALYSIS_GENERATED_DIRECTORIES,
    ) -> None:
        self.output_dir = Path(output_dir)
        if self.output_dir.is_symlink():
            if not self.output_dir.exists() or not self.output_dir.is_dir():
                raise AnalysisError(
                    f"Analysis output symlink does not target a directory: {self.output_dir}"
                )
            self._publish_dir = self.output_dir.resolve()
        else:
            self._publish_dir = self.output_dir
        publish_path = os.path.normcase(os.path.realpath(os.path.abspath(self._publish_dir)))
        protected_paths = {
            os.path.normcase(os.path.realpath(os.path.abspath(os.sep))),
            os.path.normcase(os.path.realpath(os.path.abspath(os.path.expanduser("~")))),
            os.path.normcase(os.path.realpath(os.path.abspath(os.getcwd()))),
            os.path.normcase(os.path.realpath(os.path.abspath(tempfile.gettempdir()))),
        }
        for protected_path in protected_paths:
            try:
                contains_protected = (
                    os.path.commonpath((publish_path, protected_path)) == publish_path
                )
            except ValueError:
                contains_protected = False
            if contains_protected:
                raise AnalysisError(
                    "Choose a dedicated analysis output folder; refusing to replace a filesystem, "
                    "home, temporary, or working directory."
                )
        self._owned_names = frozenset((*generated_files, *generated_directories))
        self.staging_dir: Optional[Path] = None
        for name in self._owned_names:
            if not name or Path(name).name != name:
                raise AnalysisError(f"Unsafe generated analysis artifact name: {name!r}")

    def __enter__(self) -> Path:
        parent = self._publish_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{self._publish_dir.name}.analysis-",
                suffix=".tmp",
                dir=parent,
            )
        )
        self.staging_dir = staging_dir
        try:
            if self._publish_dir.exists():
                if not self._publish_dir.is_dir():
                    raise AnalysisError(
                        f"Analysis output path is not a directory: {self.output_dir}"
                    )
                for source in self._publish_dir.iterdir():
                    if source.name in self._owned_names:
                        continue
                    destination = staging_dir / source.name
                    if source.is_symlink():
                        destination.symlink_to(
                            os.readlink(source), target_is_directory=source.is_dir()
                        )
                    elif source.is_dir():
                        shutil.copytree(source, destination, symlinks=True)
                    else:
                        shutil.copy2(source, destination)
            return staging_dir
        except BaseException:
            remove_path(str(staging_dir))
            self.staging_dir = None
            raise

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        staging_dir = self.staging_dir
        if staging_dir is None:
            return False
        if exc_type is not None:
            remove_path(str(staging_dir))
            self.staging_dir = None
            return False
        try:
            commit_staged_paths([(str(staging_dir), str(self._publish_dir))])
        finally:
            if staging_dir.exists():
                remove_path(str(staging_dir))
            self.staging_dir = None
        return False


def _published_analysis_result(
    value: Any,
    *,
    staging_dir: Path,
    output_dir: Path,
) -> Any:
    """Rewrite staged result paths to their stable, published locations."""
    if isinstance(value, dict):
        return {
            key: _published_analysis_result(
                item,
                staging_dir=staging_dir,
                output_dir=output_dir,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _published_analysis_result(item, staging_dir=staging_dir, output_dir=output_dir)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _published_analysis_result(item, staging_dir=staging_dir, output_dir=output_dir)
            for item in value
        )
    if not isinstance(value, str):
        return value
    staging_text = str(staging_dir)
    if value == staging_text:
        return str(output_dir)
    prefix = f"{staging_text}{os.sep}"
    if value.startswith(prefix):
        return str(output_dir / value[len(prefix) :])
    return value


@dataclass
class AnalysisConfig:
    detections_csv: str
    output_dir: str
    layer_id: str = ""
    subject_class: str = ""
    video_path: str = ""
    fps: float = 0.0
    pixel_distance: float = 1.0
    real_world_distance_mm: float = 1.0
    smooth: bool = True
    min_cutoff: float = DEFAULT_ONE_EURO_MIN_CUTOFF
    beta: float = DEFAULT_ONE_EURO_BETA
    d_cutoff: float = 1.0
    make_plots: bool = True
    make_annotated_video: bool = False
    run_clustering: bool = False
    export_cluster_clips: bool = False
    umap_neighbors: int = 0
    umap_min_dist: float = 0.3
    hdbscan_min_cluster_size: int = 0
    cluster_clip_length_sec: float = 2.0
    samples_per_cluster: int = 1
    rois: list[dict[str, Any]] = field(default_factory=list)
    pose_columns_by_class: dict[str, list[str]] = field(default_factory=dict)
    all_classes: bool | None = None

    @property
    def analyzes_all_classes(self) -> bool:
        # Older worker configurations used "*" as the only all-classes marker.
        return self.subject_class == "*" if self.all_classes is None else self.all_classes

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AnalysisConfig":
        return cls(
            subject_class=str(raw.get("subject_class") or ""),
            pose_columns_by_class=dict(raw.get("pose_columns_by_class") or {}),
            all_classes=raw.get("all_classes"),
            detections_csv=str(raw.get("detections_csv") or ""),
            output_dir=str(raw.get("output_dir") or ""),
            layer_id=(normalize_layer_id(raw.get("layer_id")) if raw.get("layer_id") else ""),
            video_path=str(raw.get("video_path") or ""),
            fps=float(raw.get("fps") or 0.0),
            pixel_distance=float(raw.get("pixel_distance") or 1.0),
            real_world_distance_mm=float(raw.get("real_world_distance_mm") or 1.0),
            smooth=bool(raw.get("smooth", True)),
            min_cutoff=float(raw.get("min_cutoff") or DEFAULT_ONE_EURO_MIN_CUTOFF),
            beta=float(raw.get("beta") if raw.get("beta") is not None else DEFAULT_ONE_EURO_BETA),
            d_cutoff=float(raw.get("d_cutoff") or 1.0),
            make_plots=bool(raw.get("make_plots", True)),
            make_annotated_video=bool(raw.get("make_annotated_video", False)),
            run_clustering=bool(raw.get("run_clustering", False)),
            export_cluster_clips=bool(raw.get("export_cluster_clips", False)),
            umap_neighbors=max(0, int(raw.get("umap_neighbors") or 0)),
            umap_min_dist=float(
                raw.get("umap_min_dist") if raw.get("umap_min_dist") is not None else 0.3
            ),
            hdbscan_min_cluster_size=max(0, int(raw.get("hdbscan_min_cluster_size") or 0)),
            cluster_clip_length_sec=float(raw.get("cluster_clip_length_sec") or 2.0),
            samples_per_cluster=max(1, int(raw.get("samples_per_cluster") or 1)),
            rois=normalize_rois(raw.get("rois") or []),
        )


AnalysisCanceled = OperationCanceled


def _progress(callback: ProgressCallback, step: int, total: int, message: str) -> None:
    # Every progress step is a cancellation checkpoint; raising here unwinds
    # through AnalysisOutputTransaction, which discards the staged output.
    raise_if_canceled()
    if callback is not None:
        callback(int(step), int(total), str(message))


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise AnalysisError(f"Detections CSV is missing required columns: {', '.join(missing)}")


def _first_existing_video_path(df: pd.DataFrame) -> str:
    if "video_path" not in df.columns:
        return ""
    for value in df["video_path"].dropna().unique():
        path = str(value).strip()
        if path and os.path.isfile(path):
            return path
    return ""


def _read_video_metadata(video_path: str) -> dict[str, float]:
    if not video_path or not os.path.isfile(video_path):
        return {}
    try:
        import cv2
    except Exception:
        return {}
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return {}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
        height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        return {"fps": fps, "width": width, "height": height, "frames": frames}
    finally:
        cap.release()


def _infer_fps(df: pd.DataFrame, video_path: str, requested_fps: float) -> float:
    if requested_fps > 0:
        return float(requested_fps)
    meta = _read_video_metadata(video_path)
    if meta.get("fps", 0.0) > 0:
        return float(meta["fps"])
    if "time_seconds" in df.columns:
        dt = pd.to_numeric(df["time_seconds"], errors="coerce").diff().dropna()
        dt = dt[dt > 0]
        if not dt.empty:
            return float(1.0 / dt.median())
    return 30.0


def _mm_per_pixel(config: AnalysisConfig) -> float:
    if config.pixel_distance > 0 and config.real_world_distance_mm > 0:
        return float(config.real_world_distance_mm / config.pixel_distance)
    return 1.0


def normalize_rois(raw_rois: Any) -> list[dict[str, Any]]:
    """Return validated polygon ROIs while accepting legacy rectangles."""
    if not isinstance(raw_rois, list):
        return []
    rois: list[dict[str, Any]] = []
    for raw in raw_rois:
        if not isinstance(raw, dict):
            continue
        roi_type = (
            str(raw.get("type") or ("polygon" if raw.get("points") else "rect")).strip().lower()
        )
        name = str(raw.get("name") or f"ROI {len(rois) + 1}").strip() or f"ROI {len(rois) + 1}"
        if roi_type == "polygon":
            raw_points = raw.get("points")
            if not isinstance(raw_points, (list, tuple)):
                continue
            points: list[list[float]] = []
            for point in raw_points:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    points = []
                    break
                try:
                    x, y = float(point[0]), float(point[1])
                except TypeError, ValueError:
                    points = []
                    break
                if not math.isfinite(x) or not math.isfinite(y):
                    points = []
                    break
                if not points or [x, y] != points[-1]:
                    points.append([x, y])
            if len(points) > 1 and points[0] == points[-1]:
                points.pop()
            if len({(point[0], point[1]) for point in points}) < 3:
                continue
            twice_area = sum(
                x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
            )
            if math.isclose(twice_area, 0.0, abs_tol=1e-6):
                continue
            rois.append({"name": name, "type": "polygon", "points": points})
            continue
        if roi_type != "rect":
            continue
        try:
            x1 = float(raw.get("x1"))
            y1 = float(raw.get("y1"))
            x2 = float(raw.get("x2"))
            y2 = float(raw.get("y2"))
        except TypeError, ValueError:
            continue
        if any(math.isnan(value) for value in (x1, y1, x2, y2)):
            continue
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right - left <= 0 or bottom - top <= 0:
            continue
        rois.append(
            {
                "name": name,
                "type": "rect",
                "x1": left,
                "y1": top,
                "x2": right,
                "y2": bottom,
            }
        )
    return rois


def _points_in_polygon(
    x_values: pd.Series,
    y_values: pd.Series,
    points: list[list[float]],
) -> np.ndarray:
    """Vectorized even/odd containment with polygon boundaries treated as inside."""
    xs = pd.to_numeric(x_values, errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(y_values, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(xs) & np.isfinite(ys)
    inside = np.zeros(len(xs), dtype=bool)
    boundary = np.zeros(len(xs), dtype=bool)
    tolerance = 1e-7
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        dx = x2 - x1
        dy = y2 - y1
        cross = (xs - x1) * dy - (ys - y1) * dx
        on_segment = (np.abs(cross) <= tolerance * max(1.0, abs(dx), abs(dy))) & (
            (xs >= min(x1, x2) - tolerance)
            & (xs <= max(x1, x2) + tolerance)
            & (ys >= min(y1, y2) - tolerance)
            & (ys <= max(y1, y2) + tolerance)
        )
        boundary |= on_segment & valid
        crosses = (y1 > ys) != (y2 > ys)
        denominator = dy if not math.isclose(dy, 0.0) else 1.0
        edge_x = x1 + (ys - y1) * dx / denominator
        inside ^= crosses & (xs < edge_x) & valid
    return (inside | boundary) & valid


def assign_roi_labels(
    df: pd.DataFrame,
    rois: list[dict[str, Any]],
    *,
    x_col: str = "bbox_center_x_euro",
    y_col: str = "bbox_center_y_euro",
) -> pd.DataFrame:
    """Label centers by ROI, with earlier list entries taking precedence."""
    out = df.copy()
    out["roi_label"] = "Outside"
    normalized = normalize_rois(rois)
    if not normalized or x_col not in out.columns or y_col not in out.columns:
        return out

    x_values = pd.to_numeric(out[x_col], errors="coerce")
    y_values = pd.to_numeric(out[y_col], errors="coerce")
    for roi in normalized:
        if roi["type"] == "polygon":
            mask = _points_in_polygon(x_values, y_values, roi["points"])
        else:
            mask = x_values.between(
                float(roi["x1"]), float(roi["x2"]), inclusive="both"
            ) & y_values.between(float(roi["y1"]), float(roi["y2"]), inclusive="both")
        unassigned = out["roi_label"].eq("Outside")
        out.loc[mask & unassigned, "roi_label"] = roi["name"]
    return out


def _smooth_centers(df: pd.DataFrame, fps: float, config: AnalysisConfig) -> pd.DataFrame:
    out = df.copy()
    if not config.smooth:
        out["bbox_center_x_euro"] = out["bbox_center_x"]
        out["bbox_center_y_euro"] = out["bbox_center_y"]
        return out

    try:
        from OneEuroFilter import OneEuroFilter
    except Exception as exc:
        raise AnalysisError(f"Could not import OneEuroFilter: {exc}") from exc

    freq = max(float(fps), 1.0)

    def _new_filter():
        return OneEuroFilter(freq, config.min_cutoff, config.beta, config.d_cutoff)

    # Fresh filter objects are created at the start of every contiguous run of valid
    # centers. ``OneEuroFilter.reset()`` only clears the last raw input and keeps the last
    # filtered value, so re-using one filter across a NaN gap would seed the derivative
    # estimate with stale pre-gap state and leave the output unsmoothed after the gap.
    euro_cx = None
    euro_cy = None
    filtered_cx: list[float] = []
    filtered_cy: list[float] = []
    for cx, cy in zip(out["bbox_center_x"], out["bbox_center_y"]):
        if pd.isna(cx) or pd.isna(cy):
            filtered_cx.append(math.nan)
            filtered_cy.append(math.nan)
            euro_cx = None
            euro_cy = None
            continue
        if euro_cx is None or euro_cy is None:
            euro_cx = _new_filter()
            euro_cy = _new_filter()
        filtered_cx.append(float(euro_cx(float(cx))))
        filtered_cy.append(float(euro_cy(float(cy))))
    out["bbox_center_x_euro"] = filtered_cx
    out["bbox_center_y_euro"] = filtered_cy
    return out


def _prepare_single_detection_per_frame(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = ["frame_index"]
    ascending = [True]
    if "confidence" in df.columns:
        sort_cols.append("confidence")
        ascending.append(False)
    return (
        df.sort_values(sort_cols, ascending=ascending)
        .drop_duplicates(subset="frame_index", keep="first")
        .reset_index(drop=True)
    )


def compute_features(
    df: pd.DataFrame, fps: float, mm_per_pixel: float, config: AnalysisConfig | None = None
) -> pd.DataFrame:
    """Preserve pose instances and isolate smoothing and motion by class and track."""
    _require_columns(df, ["frame_index", "bbox_center_x", "bbox_center_y"])
    data = df.copy().reset_index(drop=True)
    data["frame_index"] = pd.to_numeric(data["frame_index"], errors="coerce")
    if "detection_index" in data:
        data = data.loc[
            pd.to_numeric(data["detection_index"], errors="coerce").fillna(-1).ge(0)
        ].copy()
    data = data.dropna(subset=["frame_index"])
    if data.empty:
        raise AnalysisError("No pose detections are available for analysis.")
    names = (
        data.get("class_name", data.get("class_id", pd.Series("instance", index=data.index)))
        .fillna("instance")
        .astype(str)
    )
    tracks = data.get("track_id", pd.Series("", index=data.index)).fillna("").astype(str)
    valid_track = ~tracks.isin(["", "nan", "None", "<NA>", "-1", "-1.0"])
    tracks = tracks.map(
        lambda value: (
            str(int(float(value)))
            if value.replace(".", "", 1).isdigit() and float(value).is_integer()
            else value
        )
    )
    legacy_single = not valid_track.any() and data.groupby("frame_index").size().max() <= 1
    identities = [
        f"{name}:{track}"
        if tracked
        else f"{name}:legacy"
        if legacy_single
        else f"{name}:untracked:{index}"
        for index, (name, track, tracked) in enumerate(zip(names, tracks, valid_track))
    ]
    data["trajectory_id"] = identities
    outputs = []
    for trajectory_id, group in data.groupby("trajectory_id", sort=False):
        group = _prepare_single_detection_per_frame(group)
        gaps = group["frame_index"].diff().fillna(1).clip(lower=1) - 1
        segments = group["frame_index"].diff().ne(1).cumsum()
        for segment_id, segment in group.groupby(segments, sort=False):
            prepared = _smooth_centers(segment, fps, config) if config is not None else segment
            features = _compute_pose_segment_features(prepared, fps, mm_per_pixel)
            features["trajectory_id"] = trajectory_id
            features["trajectory_segment"] = int(segment_id)
            features["missing_frame_gap_before"] = 0
            features.loc[0, "missing_frame_gap_before"] = int(gaps.loc[segment.index[0]])
            outputs.append(features)
    result = pd.concat(outputs, ignore_index=True).sort_values(["frame_index", "trajectory_id"])
    result["cumulative_distance_mm"] = (
        result["distance_mm"].fillna(0).groupby(result["trajectory_id"]).cumsum()
    )
    return result.reset_index(drop=True)


def _compute_pose_segment_features(
    df: pd.DataFrame, fps: float, mm_per_pixel: float
) -> pd.DataFrame:
    """Compute the notebook's core per-frame kinematic features."""
    _require_columns(df, ["frame_index", "bbox_center_x", "bbox_center_y"])
    detections = _prepare_single_detection_per_frame(df)

    if "time_seconds" not in detections.columns:
        detections["time_seconds"] = detections["frame_index"] / float(fps)
    detections["frame_index"] = pd.to_numeric(detections["frame_index"], errors="coerce")
    detections["time_seconds"] = pd.to_numeric(detections["time_seconds"], errors="coerce")

    for col in ("bbox_center_x_euro", "bbox_center_y_euro"):
        if col not in detections.columns:
            raw_col = col.replace("_euro", "")
            detections[col] = detections[raw_col]

    detections["dx"] = detections["bbox_center_x_euro"].diff()
    detections["dy"] = detections["bbox_center_y_euro"].diff()

    frame_delta = detections["frame_index"].diff()
    detections["dt_frames"] = frame_delta.fillna(1).replace(0, 1)
    default_dt = 1.0 / float(fps) if fps else np.nan
    time_delta = detections["time_seconds"].diff()
    dt_seconds = time_delta.where(time_delta > 0, detections["dt_frames"] * default_dt)
    detections["dt_seconds"] = dt_seconds.fillna(detections["dt_frames"] * default_dt)

    detections["vx"] = detections["dx"] / detections["dt_seconds"]
    detections["vy"] = detections["dy"] / detections["dt_seconds"]
    detections["distance"] = np.sqrt(detections["dx"] ** 2 + detections["dy"] ** 2)
    detections["speed_px_per_frame"] = detections["distance"] / detections["dt_frames"]
    detections["speed_px_per_sec"] = detections["distance"] / detections["dt_seconds"]
    detections["acceleration"] = detections["speed_px_per_sec"].diff() / detections["dt_seconds"]
    detections["heading"] = np.arctan2(detections["vy"], detections["vx"])

    if "bbox_width" in detections.columns:
        detections["width"] = detections["bbox_width"]
    elif {"bbox_x1", "bbox_x2"}.issubset(detections.columns):
        detections["width"] = detections["bbox_x2"] - detections["bbox_x1"]
    else:
        detections["width"] = np.nan

    if "bbox_height" in detections.columns:
        detections["height"] = detections["bbox_height"]
    elif {"bbox_y1", "bbox_y2"}.issubset(detections.columns):
        detections["height"] = detections["bbox_y2"] - detections["bbox_y1"]
    else:
        detections["height"] = np.nan

    detections["aspect_ratio"] = detections["width"] / detections["height"]
    detections["area"] = detections["width"] * detections["height"]
    detections["area_change"] = detections["area"].diff().fillna(0)
    detections["aspect_change"] = detections["aspect_ratio"].diff().fillna(0)

    detections["distance_mm"] = detections["distance"] * mm_per_pixel
    detections["speed_mm_per_sec"] = detections["speed_px_per_sec"] * mm_per_pixel
    detections["vx_mm"] = detections["vx"] * mm_per_pixel
    detections["vy_mm"] = detections["vy"] * mm_per_pixel
    detections["acceleration_mm_per_sec2"] = detections["acceleration"] * mm_per_pixel
    detections["width_mm"] = detections["width"] * mm_per_pixel
    detections["height_mm"] = detections["height"] * mm_per_pixel
    detections["area_mm2"] = detections["area"] * (mm_per_pixel**2)
    detections["cumulative_distance_mm"] = detections["distance_mm"].fillna(0).cumsum()
    detections["heading_deg"] = (-np.degrees(detections["heading"]) + 360) % 360
    return detections


def summarize_features(
    df: pd.DataFrame, fps: float, mm_per_pixel: float, *, source_frames: pd.DataFrame | None = None
) -> dict[str, Any]:
    timing = df if source_frames is None else source_frames
    times = pd.to_numeric(timing["frame_index"], errors="coerce") / fps
    if "time_seconds" in timing:
        times = pd.to_numeric(timing["time_seconds"], errors="coerce").fillna(times)
    duration_s = float(times.max()) if times.notna().any() else 0.0
    total_distance_mm = (
        float(df["distance_mm"].sum(skipna=True)) if "distance_mm" in df.columns else 0.0
    )
    avg_speed = (
        float(df["speed_mm_per_sec"].mean(skipna=True))
        if "speed_mm_per_sec" in df.columns
        else math.nan
    )
    avg_accel = (
        float(df["acceleration_mm_per_sec2"].mean(skipna=True))
        if "acceleration_mm_per_sec2" in df.columns
        else math.nan
    )
    return {
        "frames": int(df["frame_index"].nunique()),
        "analysis_rows": int(len(df)),
        "trajectory_count": int(df["trajectory_id"].nunique()) if "trajectory_id" in df else 1,
        "fps": float(fps),
        "duration_s": duration_s,
        "mm_per_pixel": float(mm_per_pixel),
        "total_distance_mm": total_distance_mm,
        "total_distance_m": total_distance_mm / 1000.0,
        "average_speed_mm_per_sec": avg_speed,
        "average_acceleration_mm_per_sec2": avg_accel,
        "mean_confidence": float(df["confidence"].mean(skipna=True))
        if "confidence" in df.columns
        else math.nan,
    }


def _prefixed_frame_table(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Prefix one primary-detection table while retaining its frame join key."""
    table = df.copy()
    table["frame_index"] = pd.to_numeric(table["frame_index"], errors="coerce")
    table = table.dropna(subset=["frame_index"])
    table["frame_index"] = table["frame_index"].astype(int)
    table = table.sort_values("frame_index").drop_duplicates("frame_index", keep="first")
    return table.rename(
        columns={
            column: f"{prefix}_{column}" for column in table.columns if column != "frame_index"
        }
    )


def _first_complete_pair(
    table: pd.DataFrame,
    candidates: list[tuple[str, str, str]],
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Choose the first available x/y pair per row and record its source."""
    x_values = pd.Series(np.nan, index=table.index, dtype=float)
    y_values = pd.Series(np.nan, index=table.index, dtype=float)
    sources = pd.Series("missing", index=table.index, dtype=object)
    for x_col, y_col, source in candidates:
        if x_col not in table.columns or y_col not in table.columns:
            continue
        x_candidate = pd.to_numeric(table[x_col], errors="coerce")
        y_candidate = pd.to_numeric(table[y_col], errors="coerce")
        use = x_values.isna() & y_values.isna() & x_candidate.notna() & y_candidate.notna()
        x_values.loc[use] = x_candidate.loc[use]
        y_values.loc[use] = y_candidate.loc[use]
        sources.loc[use] = source
    return x_values, y_values, sources


def _first_complete_bbox(
    table: pd.DataFrame,
    candidates: list[tuple[str, str, str, str, str]],
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Choose the first complete bounding box per row and record its source."""
    values = [pd.Series(np.nan, index=table.index, dtype=float) for _ in range(4)]
    sources = pd.Series("missing", index=table.index, dtype=object)
    for x1_col, y1_col, x2_col, y2_col, source in candidates:
        columns = (x1_col, y1_col, x2_col, y2_col)
        if any(column not in table.columns for column in columns):
            continue
        candidate_values = [pd.to_numeric(table[column], errors="coerce") for column in columns]
        complete = candidate_values[0].notna()
        for candidate in candidate_values[1:]:
            complete &= candidate.notna()
        use = sources.eq("missing") & complete
        for output, candidate in zip(values, candidate_values):
            output.loc[use] = candidate.loc[use]
        sources.loc[use] = source
    return values[0], values[1], values[2], values[3], sources


def build_combined_analysis_outputs(
    *,
    pose_feature_csv: str,
    segmentation_feature_csv: str,
    output_dir: str,
    fps: float,
    mm_per_pixel: float,
    rois: Any = None,
) -> dict[str, Any]:
    """Outer-join primary pose/mask tracks and write a provenance-rich frame table."""
    pose = read_analysis_csv(pose_feature_csv).dropna(axis=1, how="all")
    segmentation = read_analysis_csv(segmentation_feature_csv).dropna(axis=1, how="all")
    _require_columns(pose, ["frame_index", "bbox_center_x", "bbox_center_y"])
    _require_columns(segmentation, ["frame_index", "bbox_center_x", "bbox_center_y"])

    pose = _prefixed_frame_table(pose, "pose")
    segmentation = _prefixed_frame_table(segmentation, "seg")
    combined = pose.merge(segmentation, on="frame_index", how="outer", validate="one_to_one")
    combined = combined.sort_values("frame_index").reset_index(drop=True)
    if not combined.empty:
        observed_last_frame = int(combined["frame_index"].max())
        reported_frame_count = pd.to_numeric(
            combined.get(
                "seg_segmentation_total_frames",
                pd.Series(np.nan, index=combined.index),
            ),
            errors="coerce",
        ).max()
        reported_last_frame = (
            int(reported_frame_count) - 1 if pd.notna(reported_frame_count) else -1
        )
        combined = (
            combined.set_index("frame_index")
            .reindex(range(0, max(observed_last_frame, reported_last_frame) + 1))
            .rename_axis("frame_index")
            .reset_index()
        )

    combined["pose_valid"] = (
        combined.get("pose_bbox_center_x", pd.Series(np.nan, index=combined.index)).notna()
        & combined.get("pose_bbox_center_y", pd.Series(np.nan, index=combined.index)).notna()
    )
    combined["segmentation_valid"] = (
        combined.get("seg_bbox_center_x", pd.Series(np.nan, index=combined.index)).notna()
        & combined.get("seg_bbox_center_y", pd.Series(np.nan, index=combined.index)).notna()
    )

    centroid_x, centroid_y, centroid_source = _first_complete_pair(
        combined,
        [
            ("seg_mask_centroid_x", "seg_mask_centroid_y", "segmentation_mask"),
            ("seg_bbox_center_x", "seg_bbox_center_y", "segmentation_bbox"),
            ("pose_bbox_center_x", "pose_bbox_center_y", "pose_bbox"),
        ],
    )
    combined["centroid_x"] = centroid_x
    combined["centroid_y"] = centroid_y
    combined["centroid_source"] = centroid_source

    bbox_x1, bbox_y1, bbox_x2, bbox_y2, bbox_source = _first_complete_bbox(
        combined,
        [
            (
                "seg_bbox_x1",
                "seg_bbox_y1",
                "seg_bbox_x2",
                "seg_bbox_y2",
                "segmentation_bbox",
            ),
            (
                "pose_bbox_x1",
                "pose_bbox_y1",
                "pose_bbox_x2",
                "pose_bbox_y2",
                "pose_bbox",
            ),
        ],
    )
    combined["bbox_x1"] = bbox_x1
    combined["bbox_y1"] = bbox_y1
    combined["bbox_x2"] = bbox_x2
    combined["bbox_y2"] = bbox_y2
    combined["bbox_source"] = bbox_source
    combined["bbox_width"] = combined["bbox_x2"] - combined["bbox_x1"]
    combined["bbox_height"] = combined["bbox_y2"] - combined["bbox_y1"]
    combined["bbox_area_px2"] = combined["bbox_width"] * combined["bbox_height"]

    smooth_x, smooth_y, _smooth_source = _first_complete_pair(
        combined,
        [
            ("seg_bbox_center_x_euro", "seg_bbox_center_y_euro", "segmentation"),
            ("pose_bbox_center_x_euro", "pose_bbox_center_y_euro", "pose"),
            ("centroid_x", "centroid_y", "raw"),
        ],
    )
    combined["centroid_x_smooth"] = smooth_x
    combined["centroid_y_smooth"] = smooth_y
    # The canonical box is segmentation-owned in combined mode. Centroid
    # tracking remains mask-owned and intentionally independent of box center.
    combined["bbox_center_x"] = (combined["bbox_x1"] + combined["bbox_x2"]) / 2.0
    combined["bbox_center_y"] = (combined["bbox_y1"] + combined["bbox_y2"]) / 2.0
    combined["bbox_center_x"] = combined["bbox_center_x"].where(
        combined["bbox_center_x"].notna(), combined["centroid_x"]
    )
    combined["bbox_center_y"] = combined["bbox_center_y"].where(
        combined["bbox_center_y"].notna(), combined["centroid_y"]
    )
    combined["bbox_center_x_euro"] = combined["centroid_x_smooth"]
    combined["bbox_center_y_euro"] = combined["centroid_y_smooth"]

    frame_delta = combined["frame_index"].diff()
    combined["dt_frames"] = frame_delta.fillna(1).replace(0, 1)
    clean_fps = float(fps or 30.0)
    combined["time_seconds"] = combined["frame_index"] / clean_fps
    combined["dt_seconds"] = combined["dt_frames"] / clean_fps
    combined["dx"] = combined["centroid_x_smooth"].diff()
    combined["dy"] = combined["centroid_y_smooth"].diff()
    combined["distance_px"] = np.sqrt(combined["dx"] ** 2 + combined["dy"] ** 2)
    combined["vx_px_per_sec"] = combined["dx"] / combined["dt_seconds"]
    combined["vy_px_per_sec"] = combined["dy"] / combined["dt_seconds"]
    combined["speed_px_per_sec"] = combined["distance_px"] / combined["dt_seconds"]
    combined["distance"] = combined["distance_px"]
    combined["vx"] = combined["vx_px_per_sec"]
    combined["vy"] = combined["vy_px_per_sec"]
    combined["speed_px_per_frame"] = combined["distance_px"] / combined["dt_frames"]
    combined["acceleration"] = combined["speed_px_per_sec"].diff() / combined["dt_seconds"]
    combined["distance_mm"] = combined["distance_px"] * float(mm_per_pixel)
    combined["vx_mm_per_sec"] = combined["vx_px_per_sec"] * float(mm_per_pixel)
    combined["vy_mm_per_sec"] = combined["vy_px_per_sec"] * float(mm_per_pixel)
    combined["vx_mm"] = combined["vx_mm_per_sec"]
    combined["vy_mm"] = combined["vy_mm_per_sec"]
    combined["speed_mm_per_sec"] = combined["speed_px_per_sec"] * float(mm_per_pixel)
    combined["acceleration_mm_per_sec2"] = (
        combined["speed_mm_per_sec"].diff() / combined["dt_seconds"]
    )
    movement_radians = np.arctan2(combined["vy_px_per_sec"], combined["vx_px_per_sec"])
    combined["heading"] = movement_radians
    combined["movement_heading_deg"] = (-np.degrees(movement_radians) + 360) % 360
    combined["heading_deg"] = combined["movement_heading_deg"]
    combined["cumulative_distance_mm"] = combined["distance_mm"].fillna(0).cumsum()
    combined["width"] = combined["bbox_width"]
    combined["height"] = combined["bbox_height"]
    combined["area"] = combined["bbox_area_px2"]
    combined["aspect_ratio"] = combined["width"] / combined["height"].replace(0, np.nan)
    combined["area_change"] = combined["area"].diff()
    combined["aspect_change"] = combined["aspect_ratio"].diff()
    combined["width_mm"] = combined["width"] * float(mm_per_pixel)
    combined["height_mm"] = combined["height"] * float(mm_per_pixel)
    combined["area_mm2"] = combined["area"] * float(mm_per_pixel) ** 2

    normalized_rois = normalize_rois(rois or [])
    keypoint_roi_columns: list[str] = []
    if normalized_rois:
        combined = assign_roi_labels(
            combined,
            normalized_rois,
            x_col="centroid_x_smooth",
            y_col="centroid_y_smooth",
        )
        keypoint_names = sorted(
            column[len("pose_kp_") : -len("_x")]
            for column in combined.columns
            if column.startswith("pose_kp_")
            and column.endswith("_x")
            and f"{column[:-2]}_y" in combined.columns
        )
        for name in keypoint_names:
            labels = assign_roi_labels(
                combined,
                normalized_rois,
                x_col=f"pose_kp_{name}_x",
                y_col=f"pose_kp_{name}_y",
            )
            roi_column = f"roi_{name}"
            combined[roi_column] = labels["roi_label"]
            keypoint_roi_columns.append(roi_column)
    else:
        combined["roi_label"] = "Outside"

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    feature_csv = destination / "combined_features.csv"
    summary_json = destination / "combined_summary.json"
    keypoint_roi_summary_csv = destination / "keypoint_roi_summary.csv"
    combined.to_csv(feature_csv, index=False)

    keypoint_roi_rows: list[dict[str, Any]] = []
    for column in keypoint_roi_columns:
        keypoint_name = column[len("roi_") :]
        counts = combined[column].fillna("Outside").value_counts(dropna=False)
        for roi_label, frames in counts.items():
            keypoint_roi_rows.append(
                {
                    "keypoint": keypoint_name,
                    "roi_label": str(roi_label),
                    "frames": int(frames),
                    "duration_s": float(frames) / clean_fps,
                }
            )
    if keypoint_roi_rows:
        pd.DataFrame(keypoint_roi_rows).to_csv(keypoint_roi_summary_csv, index=False)

    source_counts = {
        str(source): int(count)
        for source, count in combined["centroid_source"].value_counts(dropna=False).items()
    }
    bbox_source_counts = {
        str(source): int(count)
        for source, count in combined["bbox_source"].value_counts(dropna=False).items()
    }
    total_distance_mm = float(combined["distance_mm"].sum(skipna=True))
    summary: dict[str, Any] = {
        "analysis_kind": "combined",
        "frames": int(len(combined)),
        "fps": clean_fps,
        "duration_s": float(combined["time_seconds"].max()) if len(combined) else 0.0,
        "mm_per_pixel": float(mm_per_pixel),
        "total_distance_mm": total_distance_mm,
        "total_distance_m": total_distance_mm / 1000.0,
        "average_speed_mm_per_sec": float(combined["speed_mm_per_sec"].mean(skipna=True)),
        "average_acceleration_mm_per_sec2": float(
            combined["acceleration_mm_per_sec2"].mean(skipna=True)
        ),
        "pose_valid_frames": int(combined["pose_valid"].sum()),
        "segmentation_valid_frames": int(combined["segmentation_valid"].sum()),
        "missing_centroid_frames": int(combined["centroid_source"].eq("missing").sum()),
        "centroid_source_counts": source_counts,
        "bbox_source_counts": bbox_source_counts,
        "roi_count": len(normalized_rois),
        "pose_feature_csv": os.path.abspath(pose_feature_csv),
        "segmentation_feature_csv": os.path.abspath(segmentation_feature_csv),
    }
    roi_outputs: dict[str, Any] = {}
    if normalized_rois:
        roi_outputs = create_roi_outputs(combined, destination, clean_fps)
        summary["roi_summary"] = roi_outputs.get("roi_summary", [])
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "layer_id": "combined",
        "feature_csv": str(feature_csv),
        "summary_json": str(summary_json),
        "summary": summary,
        "output_dir": str(destination),
        "roi_summary_csv": roi_outputs.get("roi_summary_csv", ""),
        "roi_transition_csv": roi_outputs.get("roi_transition_csv", ""),
        "roi_summary": roi_outputs.get("roi_summary", []),
        "keypoint_roi_summary_csv": (str(keypoint_roi_summary_csv) if keypoint_roi_rows else ""),
        "plot_paths": roi_outputs.get("roi_plot_paths", []),
    }


def _setup_plotting():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import seaborn as sns

    return plt, sns


def _first_video_frame(video_path: str):
    if not video_path or not os.path.isfile(video_path):
        return None
    try:
        import cv2
    except Exception:
        return None
    cap = cv2.VideoCapture(video_path)
    try:
        ok, frame = cap.read()
        if not ok:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


class _PyAVH264VideoWriter:
    """Stream BGR frames to an isolated, atomic PyAV H.264 export."""

    def __init__(
        self,
        output_path: Path,
        fps: float,
        width: int,
        height: int,
    ) -> None:
        self.output_path = os.path.abspath(os.fspath(output_path))
        self.source_width = int(width)
        self.source_height = int(height)
        self.encoded_width = self.source_width + self.source_width % 2
        self.encoded_height = self.source_height + self.source_height % 2
        self.staged_path = staging_path_for(self.output_path)
        self.process = None
        self.stderr_file = tempfile.TemporaryFile(mode="w+b")
        self.closed = False

        try:
            worker_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "squeakpose",
                "workers",
                "video_encoder.py",
            )
            command = [
                sys.executable,
                worker_path,
                "--output",
                self.staged_path,
                "--fps",
                repr(float(fps)),
                "--width",
                str(self.source_width),
                "--height",
                str(self.source_height),
            ]
            popen_kwargs: dict[str, Any] = {}
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.stderr_file,
                bufsize=0,
                **popen_kwargs,
            )
            ready = self.process.stdout.readline() if self.process.stdout is not None else b""
            if ready != b"READY\n":
                self.process.wait()
                raise AnalysisError(self._worker_error("PyAV encoder failed to start"))
        except Exception as exc:
            self._discard()
            if isinstance(exc, AnalysisError):
                raise
            raise AnalysisError(
                f"Could not open the PyAV H.264 encoder for {output_path}: {exc}"
            ) from exc

    def __enter__(self) -> "_PyAVH264VideoWriter":
        return self

    def __exit__(self, exc_type, _exc, _traceback) -> bool:
        if exc_type is None:
            self.close()
        else:
            self._discard()
        return False

    def write(self, frame: Any) -> None:
        if self.closed or self.process is None or self.process.stdin is None:
            raise AnalysisError("Cannot write to a closed video export.")
        array = np.asarray(frame)
        expected_shape = (self.source_height, self.source_width, 3)
        if array.shape != expected_shape or array.dtype != np.uint8:
            raise AnalysisError(
                "Video frame does not match the export format: "
                f"expected uint8 BGR {expected_shape}, got {array.dtype} {array.shape}."
            )
        try:
            self.process.stdin.write(array.tobytes(order="C"))
        except (BrokenPipeError, OSError) as exc:
            self.process.wait()
            raise AnalysisError(self._worker_error(f"Could not encode video frame: {exc}")) from exc

    def close(self) -> None:
        if self.closed:
            return
        try:
            if self.process is None or self.process.stdin is None:
                raise AnalysisError("The video encoder was not initialized.")
            self.process.stdin.close()
            return_code = self.process.wait()
            if return_code != 0:
                raise AnalysisError(self._worker_error("PyAV could not finalize the video export"))
            self._close_process_handles()
            commit_staged_paths([(self.staged_path, self.output_path)])
            self.closed = True
        except Exception as exc:
            self._discard()
            if isinstance(exc, AnalysisError):
                raise
            raise AnalysisError(
                f"Could not finalize video export {self.output_path}: {exc}"
            ) from exc

    def _discard(self) -> None:
        if self.closed:
            return
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except Exception:
                try:
                    self.process.kill()
                    self.process.wait(timeout=5)
                except Exception:
                    pass
        self._close_process_handles()
        try:
            remove_path(self.staged_path)
        except Exception:
            pass
        self.closed = True

    def _worker_error(self, fallback: str) -> str:
        try:
            self.stderr_file.flush()
            self.stderr_file.seek(0)
            detail = self.stderr_file.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        return detail or fallback

    def _close_process_handles(self) -> None:
        if self.process is not None:
            for handle in (self.process.stdin, self.process.stdout):
                if handle is not None and not handle.closed:
                    try:
                        handle.close()
                    except Exception:
                        pass
        if not self.stderr_file.closed:
            self.stderr_file.close()


@lru_cache(maxsize=1)
def _nvenc_available() -> bool:
    """Return whether system FFmpeg can use the NVIDIA H.264 encoder now."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    probe_width = 256
    probe_height = 256
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-video_size",
        f"{probe_width}x{probe_height}",
        "-framerate",
        "1",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-an",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(
            command,
            input=bytes(probe_width * probe_height * 3),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return False
    return result.returncode == 0


class _FFmpegNVENCH264VideoWriter:
    """Stream BGR frames to FFmpeg's hardware NVIDIA H.264 encoder."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self.output_path = os.path.abspath(os.fspath(output_path))
        self.source_width = int(width)
        self.source_height = int(height)
        self.staged_path = staging_path_for(self.output_path)
        self.stderr_file = tempfile.TemporaryFile(mode="w+b")
        self.process = None
        self.closed = False
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self._discard()
            raise AnalysisError("FFmpeg is required for NVIDIA video encoding.")
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-video_size",
            f"{self.source_width}x{self.source_height}",
            "-framerate",
            repr(float(fps)),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "21",
            "-b:v",
            "0",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            self.staged_path,
        ]
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.stderr_file,
                bufsize=0,
            )
        except Exception as exc:
            self._discard()
            raise AnalysisError(f"Could not start NVIDIA video encoder: {exc}") from exc

    def __enter__(self) -> "_FFmpegNVENCH264VideoWriter":
        return self

    def __exit__(self, exc_type, _exc, _traceback) -> bool:
        if exc_type is None:
            self.close()
        else:
            self._discard()
        return False

    def write(self, frame: Any) -> None:
        if self.closed or self.process is None or self.process.stdin is None:
            raise AnalysisError("Cannot write to a closed video export.")
        array = np.asarray(frame)
        expected_shape = (self.source_height, self.source_width, 3)
        if array.shape != expected_shape or array.dtype != np.uint8:
            raise AnalysisError(
                "Video frame does not match the export format: "
                f"expected uint8 BGR {expected_shape}, got {array.dtype} {array.shape}."
            )
        try:
            self.process.stdin.write(array.tobytes(order="C"))
        except (BrokenPipeError, OSError) as exc:
            self.process.wait()
            raise AnalysisError(self._worker_error("NVIDIA video encoding failed")) from exc

    def close(self) -> None:
        if self.closed:
            return
        try:
            if self.process is None or self.process.stdin is None:
                raise AnalysisError("The NVIDIA video encoder was not initialized.")
            self.process.stdin.close()
            return_code = self.process.wait()
            if return_code != 0:
                raise AnalysisError(self._worker_error("NVIDIA video encoding failed"))
            self._close_handles()
            commit_staged_paths([(self.staged_path, self.output_path)])
            self.closed = True
        except Exception:
            self._discard()
            raise

    def _worker_error(self, fallback: str) -> str:
        try:
            self.stderr_file.flush()
            self.stderr_file.seek(0)
            detail = self.stderr_file.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        return detail or fallback

    def _close_handles(self) -> None:
        if self.process is not None and self.process.stdin is not None:
            if not self.process.stdin.closed:
                self.process.stdin.close()
        if not self.stderr_file.closed:
            self.stderr_file.close()

    def _discard(self) -> None:
        if self.closed:
            return
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except Exception:
                try:
                    self.process.kill()
                    self.process.wait(timeout=5)
                except Exception:
                    pass
        self._close_handles()
        try:
            remove_path(self.staged_path)
        except Exception:
            pass
        self.closed = True


def _open_h264_video_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> _PyAVH264VideoWriter | _FFmpegNVENCH264VideoWriter:
    """Prefer NVIDIA hardware encoding and retain portable software fallback."""
    if width <= 0 or height <= 0:
        raise AnalysisError(f"Cannot export video with invalid frame size {width}x{height}.")
    if not math.isfinite(float(fps)) or float(fps) <= 0:
        raise AnalysisError(f"Cannot export video with invalid frame rate {fps}.")
    # Some NVIDIA drivers advertise NVENC even when the requested frame is
    # below the encoder's minimum supported dimensions. Keep those tiny
    # exports on the portable writer so failure cannot arrive after frames
    # have already been submitted.
    nvenc_dimensions_supported = width >= 256 and height >= 256
    if nvenc_dimensions_supported and _nvenc_available():
        try:
            return _FFmpegNVENCH264VideoWriter(output_path, fps, width, height)
        except AnalysisError:
            # The probe and actual process startup can race a driver reset or
            # resource limit. The established software writer remains safe.
            pass
    return _PyAVH264VideoWriter(output_path, fps, width, height)


def _plot_if_column(
    df: pd.DataFrame, x_col: str, y_col: str, path: Path, ylabel: str, title: str
) -> Optional[str]:
    if y_col not in df.columns or x_col not in df.columns:
        return None
    plt, sns = _setup_plotting()
    fig, ax = plt.subplots(figsize=(12, 4))
    if "trajectory_id" in df:
        for _, segment in df.groupby(["trajectory_id", "trajectory_segment"], sort=False):
            ax.plot(segment[x_col], segment[y_col], linewidth=1)
    else:
        sns.lineplot(data=df, x=x_col, y=y_col, ax=ax)
    ax.set_xlabel("Frame")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    sns.despine(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path)


def _draw_roi_overlays(ax, rois: list[dict[str, Any]]) -> None:
    normalized = normalize_rois(rois)
    if not normalized:
        return
    import matplotlib.patches as patches

    for roi in reversed(normalized):
        if roi["type"] == "polygon":
            points = np.asarray(roi["points"], dtype=float)
            patch = patches.Polygon(
                points,
                closed=True,
                linewidth=1.6,
                edgecolor="#f5b942",
                facecolor="none",
                alpha=0.95,
            )
            ax.add_patch(patch)
            label_x, label_y = points.mean(axis=0)
            ax.text(
                label_x,
                label_y,
                str(roi["name"]),
                color="#111820",
                fontsize=8,
                ha="center",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "#f5b942",
                    "edgecolor": "none",
                    "alpha": 0.9,
                },
            )
            continue
        x1 = float(roi["x1"])
        y1 = float(roi["y1"])
        width = float(roi["x2"]) - x1
        height = float(roi["y2"]) - y1
        rect = patches.Rectangle(
            (x1, y1),
            width,
            height,
            linewidth=1.6,
            edgecolor="#f5b942",
            facecolor="none",
            alpha=0.95,
        )
        ax.add_patch(rect)
        ax.text(
            x1 + width / 2.0,
            y1 + height / 2.0,
            str(roi["name"]),
            color="#111820",
            fontsize=8,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#f5b942",
                "edgecolor": "none",
                "alpha": 0.9,
            },
        )


def _records_for_json(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


def create_roi_outputs(df: pd.DataFrame, output_dir: Path, fps: float) -> dict[str, Any]:
    """Write ROI occupancy/transition summaries and plots."""
    if "roi_label" not in df.columns:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    roi_df = df.copy()
    roi_df["roi_label"] = roi_df["roi_label"].fillna("Outside").astype(str)
    if "dt_seconds" in roi_df.columns:
        duration = pd.to_numeric(roi_df["dt_seconds"], errors="coerce").fillna(0.0)
    else:
        duration = pd.Series(1.0 / float(fps or 30.0), index=roi_df.index)
    roi_df["_roi_duration_s"] = duration

    summary = (
        roi_df.groupby("roi_label", dropna=False)
        .agg(
            frames=("frame_index", "count"),
            duration_s=("_roi_duration_s", "sum"),
            total_distance_mm=("distance_mm", "sum"),
            average_speed_mm_per_sec=("speed_mm_per_sec", "mean"),
        )
        .reset_index()
        .sort_values(["duration_s", "frames"], ascending=False)
    )
    summary_csv = output_dir / "roi_summary.csv"
    summary.to_csv(summary_csv, index=False)

    labels = roi_df["roi_label"].reset_index(drop=True)
    transition_csv = ""
    transition = pd.DataFrame()
    if len(labels) > 1:
        ordered = roi_df.reset_index(drop=True)
        if "trajectory_id" in ordered:
            previous_labels = ordered.groupby("trajectory_id", sort=False)["roi_label"].shift()
            previous_frames = ordered.groupby("trajectory_id", sort=False)["frame_index"].shift()
            valid = (pd.to_numeric(ordered["frame_index"], errors="coerce") - previous_frames).eq(1)
        else:
            previous_labels = labels.shift()
            valid = pd.Series(True, index=ordered.index)
        pairs = pd.DataFrame({"from_roi": previous_labels, "to_roi": labels})
        pairs = pairs.loc[valid].dropna()
        transition = pd.crosstab(pairs["from_roi"], pairs["to_roi"])
        if "trajectory_id" in ordered:
            roi_names = sorted(labels.unique())
            transition = transition.reindex(index=roi_names, columns=roi_names, fill_value=0)
        transition_path = output_dir / "roi_transition_matrix.csv"
        transition.to_csv(transition_path)
        transition_csv = str(transition_path)

    plot_paths: list[str] = []
    plt, sns = _setup_plotting()
    if not summary.empty:
        fig, ax = plt.subplots(figsize=(8, max(3, min(10, len(summary) * 0.45 + 1.5))))
        sns.barplot(data=summary, x="duration_s", y="roi_label", color="#4c72b0", ax=ax)
        ax.set_xlabel("Seconds")
        ax.set_ylabel("ROI")
        ax.set_title("Time in ROI")
        sns.despine(fig)
        fig.tight_layout()
        path = output_dir / "roi_time_seconds.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        plot_paths.append(str(path))

    if not transition.empty:
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(transition, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title("ROI Transitions")
        ax.set_xlabel("To ROI")
        ax.set_ylabel("From ROI")
        fig.tight_layout()
        path = output_dir / "roi_transition_matrix.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        plot_paths.append(str(path))

    return {
        "roi_summary_csv": str(summary_csv),
        "roi_transition_csv": transition_csv,
        "roi_plot_paths": plot_paths,
        "roi_summary": _records_for_json(summary),
    }


def _max_frame_dimension(df: pd.DataFrame, column: str) -> int:
    """Return the largest finite value in ``column`` as an int, or 0 when none exists."""
    if column not in df.columns:
        return 0
    sizes = pd.to_numeric(df[column], errors="coerce").dropna()
    if sizes.empty:
        return 0
    return int(sizes.max())


def create_plots(
    df: pd.DataFrame,
    output_dir: Path,
    video_path: str = "",
    rois: Any = None,
    *,
    include_motion_diagnostics: bool = True,
) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt, sns = _setup_plotting()
    paths: list[str] = []
    plot_df = df.copy()
    if "time_seconds" in plot_df.columns:
        plot_df["time_minutes"] = pd.to_numeric(plot_df["time_seconds"], errors="coerce") / 60.0
        time_column = "time_minutes"
        time_label = "Time (min)"
    else:
        time_column = "frame_index"
        time_label = "Frame"

    if "confidence" in plot_df.columns:
        fig, ax = plt.subplots(figsize=(12, 4))
        sns.scatterplot(data=plot_df, x=time_column, y="confidence", edgecolor=None, s=5, ax=ax)
        ax.set_xlabel(time_label)
        ax.set_ylabel("Confidence")
        ax.set_title("Detection Confidence by Frame")
        sns.despine(fig)
        fig.tight_layout()
        path = output_dir / "confidence_by_frame.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path))

    speed_cols = [
        ("speed_preprocess_ms", "Preprocess"),
        ("speed_inference_ms", "Inference"),
        ("speed_postprocess_ms", "Postprocess"),
    ]
    existing_speed = [(col, label) for col, label in speed_cols if col in df.columns]
    if existing_speed:
        fig, axes = plt.subplots(
            1, len(existing_speed), figsize=(5 * len(existing_speed), 4), squeeze=False
        )
        for ax, (col, label) in zip(axes[0], existing_speed):
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            ax.boxplot(
                values,
                orientation="horizontal",
                patch_artist=True,
                boxprops={"facecolor": "#4c72b0", "alpha": 0.75},
                medianprops={"color": "white"},
            )
            ax.axvline(values.mean(), color="red", linestyle="--", linewidth=1)
            ax.set_title(f"{label} Time per Frame")
            ax.set_xlabel("Milliseconds")
            ax.set_yticks([])
        fig.tight_layout()
        path = output_dir / "processing_speed_boxplots.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path))

    if include_motion_diagnostics:
        for y_col, ylabel, title, filename in [
            ("distance_mm", "Distance (mm)", "Distance Traveled", "distance_mm.png"),
            ("speed_mm_per_sec", "Speed (mm/s)", "Speed", "speed_mm_per_sec.png"),
        ]:
            plot_path = _plot_if_column(
                plot_df,
                time_column,
                y_col,
                output_dir / filename,
                ylabel,
                title,
            )
            if plot_path:
                paths.append(plot_path)

        if "acceleration_mm_per_sec2" in plot_df.columns:
            dt = pd.to_numeric(
                plot_df.get("dt_seconds", pd.Series(np.nan, index=plot_df.index)),
                errors="coerce",
            ).median()
            window = max(1, int(round(1.0 / dt))) if pd.notna(dt) and dt > 0 else 1
            fig, ax = plt.subplots(figsize=(12, 4))
            groups = (
                plot_df.groupby(["trajectory_id", "trajectory_segment"], sort=False)
                if "trajectory_id" in plot_df
                else [(None, plot_df)]
            )
            for _, group in groups:
                values = pd.to_numeric(group["acceleration_mm_per_sec2"], errors="coerce").abs()
                ax.plot(
                    group[time_column],
                    values,
                    alpha=0.25,
                    linewidth=0.5,
                    label="Instantaneous magnitude",
                )
                ax.plot(
                    group[time_column],
                    values.rolling(window, min_periods=1).mean(),
                    linewidth=1,
                    label="1 s mean magnitude",
                )
            ax.set(
                title="Acceleration Magnitude",
                xlabel=time_label,
                ylabel="Absolute acceleration (mm/s²)",
            )
            ax.legend()
            sns.despine(fig)
            fig.tight_layout()
            path = output_dir / "acceleration_mm_per_sec2.png"
            fig.savefig(path, dpi=140)
            plt.close(fig)
            paths.append(str(path))

    if "heading" in df.columns:
        heading_mask = df["heading"].notna()
        if "speed_mm_per_sec" in df.columns:
            heading_mask &= pd.to_numeric(df["speed_mm_per_sec"], errors="coerce").ge(5.0)
        clean_heading = df.loc[heading_mask, "heading"]
        if not clean_heading.empty:
            fig = plt.figure(figsize=(6, 6))
            ax = fig.add_subplot(111, polar=True)
            ax.hist(clean_heading, bins=60, density=True)
            ax.set_theta_zero_location("E")
            ax.set_theta_direction(1)
            ax.set_title("Movement Heading (speed ≥ 5 mm/s)", y=1.1)
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
            fig.tight_layout()
            path = output_dir / "heading_polar.png"
            fig.savefig(path, dpi=140)
            plt.close(fig)
            paths.append(str(path))

    if {"bbox_center_x_euro", "bbox_center_y_euro", "frame_index"}.issubset(df.columns):
        frame = _first_video_frame(video_path)
        fig, ax = plt.subplots(figsize=(8, 8))
        if frame is not None:
            ax.imshow(frame)
        else:
            width = _max_frame_dimension(df, "image_width")
            height = _max_frame_dimension(df, "image_height")
            if width > 0 and height > 0:
                ax.set_xlim(0, width)
                ax.set_ylim(height, 0)
        color_values = (
            pd.to_numeric(df["time_seconds"], errors="coerce") / 60.0
            if "time_seconds" in df.columns
            else df["frame_index"]
        )
        color_label = "Time (min)" if "time_seconds" in df.columns else "Frame"
        scatter = ax.scatter(
            df["bbox_center_x_euro"],
            df["bbox_center_y_euro"],
            c=color_values,
            cmap="viridis",
            s=2,
        )
        _draw_roi_overlays(ax, rois or [])
        ax.set_title("Trajectory")
        ax.set_xlabel("X position (pixels)")
        ax.set_ylabel("Y position (pixels)")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(scatter, ax=ax, label=color_label)
        fig.tight_layout()
        path = output_dir / "trajectory.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path))

        clean = df.dropna(subset=["bbox_center_x_euro", "bbox_center_y_euro"])
        if not clean.empty:
            frame_width = _max_frame_dimension(clean, "image_width")
            frame_height = _max_frame_dimension(clean, "image_height")
            if frame is not None:
                frame_height, frame_width = frame.shape[:2]
            if frame_width > 0 and frame_height > 0:
                heatmap, xedges, yedges = np.histogram2d(
                    clean["bbox_center_x_euro"],
                    clean["bbox_center_y_euro"],
                    bins=50,
                    range=[[0, frame_width], [0, frame_height]],
                )
                fig, ax = plt.subplots(figsize=(8, 8))
                if frame is not None:
                    ax.imshow(frame)
                ax.imshow(
                    heatmap.T,
                    cmap="jet",
                    alpha=0.65,
                    extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                    origin="lower",
                    interpolation="bilinear",
                )
                _draw_roi_overlays(ax, rois or [])
                ax.invert_yaxis()
                ax.set_title("Occupancy Heatmap")
                ax.set_xlabel("X position (pixels)")
                ax.set_ylabel("Y position (pixels)")
                fig.tight_layout()
                path = output_dir / "occupancy_heatmap.png"
                fig.savefig(path, dpi=140)
                plt.close(fig)
                paths.append(str(path))

    return paths


def draw_antialiased_polyline(
    frame: Any,
    points: Any,
    color: tuple[int, int, int],
    cv2: Any,
    *,
    thickness: int = 2,
    closed: bool = True,
    shift: int = 4,
) -> None:
    """Draw fractional polygon coordinates with subpixel antialiasing."""
    coordinates = np.asarray(points, dtype=np.float64).reshape((-1, 2))
    if len(coordinates) < 2 or not np.isfinite(coordinates).all():
        return
    fixed = np.rint(coordinates * (1 << shift)).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(
        frame,
        [fixed],
        closed,
        color,
        thickness,
        lineType=cv2.LINE_AA,
        shift=shift,
    )


def draw_supersampled_polygon_overlay(
    frame: Any,
    points: Any,
    color: tuple[int, int, int],
    cv2: Any,
    *,
    alpha: float = 0.28,
    supersample: int = 2,
    outline_thickness: int = 2,
) -> None:
    """Composite a supersampled mask fill and an antialiased subpixel outline."""
    coordinates = np.asarray(points, dtype=np.float64).reshape((-1, 2))
    if len(coordinates) < 3 or not np.isfinite(coordinates).all():
        return
    height, width = frame.shape[:2]
    padding = max(2, int(outline_thickness) + 1)
    x1 = max(0, int(math.floor(coordinates[:, 0].min())) - padding)
    y1 = max(0, int(math.floor(coordinates[:, 1].min())) - padding)
    x2 = min(width, int(math.ceil(coordinates[:, 0].max())) + padding + 1)
    y2 = min(height, int(math.ceil(coordinates[:, 1].max())) + padding + 1)
    if x2 <= x1 or y2 <= y1:
        return

    scale = max(2, int(supersample))
    local = coordinates - np.asarray([x1, y1], dtype=np.float64)
    scaled = np.rint(local * scale).astype(np.int32).reshape((-1, 1, 2))
    mask_high = np.zeros(((y2 - y1) * scale, (x2 - x1) * scale), dtype=np.uint8)
    cv2.fillPoly(mask_high, [scaled], 255, lineType=cv2.LINE_AA)
    mask = cv2.resize(mask_high, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    opacity = (mask.astype(np.float32) * (float(alpha) / 255.0))[..., None]
    crop = frame[y1:y2, x1:x2]
    blended = (
        crop.astype(np.float32) * (1.0 - opacity)
        + np.asarray(color, dtype=np.float32).reshape((1, 1, 3)) * opacity
    )
    crop[:] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    draw_antialiased_polyline(
        frame,
        coordinates,
        color,
        cv2,
        thickness=outline_thickness,
        closed=True,
    )


def render_annotated_video(
    df: pd.DataFrame,
    video_path: str,
    output_path: Path,
    fps: float,
    rois: Any = None,
) -> Optional[str]:
    if not video_path or not os.path.isfile(video_path):
        return None
    try:
        import cv2
    except Exception as exc:
        raise AnalysisError(f"OpenCV is required for annotated video export: {exc}") from exc

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
    rows_by_frame = {
        int(frame_index): [row for _, row in group.iterrows()]
        for frame_index, group in df.dropna(subset=["frame_index"]).groupby("frame_index")
    }
    normalized_rois = normalize_rois(rois or [])

    frame_idx = 0
    try:
        with _open_h264_video_writer(output_path, video_fps, width, height) as writer:
            while True:
                raise_if_canceled()
                ok, frame = cap.read()
                if not ok:
                    break
                for roi in reversed(normalized_rois):
                    if roi["type"] == "polygon":
                        points = np.asarray(roi["points"], dtype=np.float64).reshape((-1, 2))
                        draw_antialiased_polyline(frame, points, (66, 191, 245), cv2, thickness=2)
                        label_x, label_y = np.mean(points, axis=0).astype(int)
                        cv2.putText(
                            frame,
                            str(roi["name"]),
                            (int(label_x), max(int(label_y), 18)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (66, 191, 245),
                            2,
                            lineType=cv2.LINE_AA,
                        )
                        continue
                    x1, y1, x2, y2 = [
                        int(round(float(roi[key]))) for key in ("x1", "y1", "x2", "y2")
                    ]
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (66, 191, 245),
                        2,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        str(roi["name"]),
                        (x1 + 4, max(y1 + 18, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (66, 191, 245),
                        2,
                        lineType=cv2.LINE_AA,
                    )
                frame_rows = rows_by_frame.get(frame_idx, [])
                line_height = max(12, min(25, (height - 20) // max(3 * len(frame_rows), 1)))
                for instance_index, row in enumerate(frame_rows):
                    text_y = 20 + instance_index * 3 * line_height
                    bbox_vals = [
                        row.get("bbox_x1"),
                        row.get("bbox_y1"),
                        row.get("bbox_x2"),
                        row.get("bbox_y2"),
                    ]
                    if not any(pd.isna(v) for v in bbox_vals):
                        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_vals]
                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (255, 0, 0),
                            2,
                            lineType=cv2.LINE_AA,
                        )
                    cx = row.get("bbox_center_x_euro")
                    cy = row.get("bbox_center_y_euro")
                    if not pd.isna(cx) and not pd.isna(cy):
                        cv2.circle(
                            frame,
                            (int(round(float(cx))), int(round(float(cy)))),
                            4,
                            (0, 0, 255),
                            -1,
                            lineType=cv2.LINE_AA,
                        )
                    class_name = row.get("analysis_class") or row.get("class_name") or "instance"
                    track = row.get("track_id", "")
                    text = f"Frame: {frame_idx} | {class_name} track {track}"
                    if not pd.isna(row.get("cumulative_distance_mm")):
                        text += f" | Distance: {float(row['cumulative_distance_mm']):.1f} mm"
                    cv2.putText(
                        frame,
                        text,
                        (10, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        2,
                        lineType=cv2.LINE_AA,
                    )
                    speed_val = row.get("speed_mm_per_sec")
                    if not pd.isna(speed_val):
                        cv2.putText(
                            frame,
                            f"Speed: {float(speed_val):.1f} mm/s",
                            (10, text_y + line_height),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 255),
                            2,
                            lineType=cv2.LINE_AA,
                        )
                    roi_label = row.get("roi_label")
                    if isinstance(roi_label, str) and roi_label:
                        cv2.putText(
                            frame,
                            f"ROI: {roi_label}",
                            (10, text_y + 2 * line_height),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 255),
                            2,
                            lineType=cv2.LINE_AA,
                        )
                writer.write(frame)
                frame_idx += 1
    finally:
        cap.release()
    return str(output_path)


def _rolling_behavior_features(df: pd.DataFrame, columns: list[str], window: int) -> pd.DataFrame:
    """Build temporal windows within one track and contiguous segment at a time."""
    parts = []
    if "trajectory_id" in df:
        keys = ["trajectory_id"]
        if "trajectory_segment" in df:
            keys.append("trajectory_segment")
        groups = df.groupby(keys, sort=False)
    else:
        groups = [(None, df)]
    for _, group in groups:
        group = group.sort_values("frame_index") if "frame_index" in group else group
        clean = group[columns].replace([np.inf, -np.inf], np.nan)
        if "trajectory_id" in group and "frame_index" in group:
            segments = pd.to_numeric(group["frame_index"], errors="coerce").diff().ne(1).cumsum()
            segments = [segment for _, segment in clean.groupby(segments, sort=False)]
        else:
            segments = [clean]
        for segment in segments:
            parts.append(
                segment.rolling(window=window, min_periods=window, center=True).agg(["mean", "std"])
            )
    rolled = pd.concat(parts).sort_index() if parts else pd.DataFrame()
    if not rolled.empty:
        rolled.columns = [f"{column}_{stat}_1s" for column, stat in rolled.columns]
    return rolled


def run_behavior_clustering(
    df: pd.DataFrame,
    fps: float,
    output_dir: Path,
    *,
    umap_neighbors: int = 0,
    umap_min_dist: float = 0.3,
    hdbscan_min_cluster_size: int = 0,
) -> tuple[pd.DataFrame, list[str]]:
    try:
        import hdbscan
        import umap
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        raise AnalysisError(f"UMAP/HDBSCAN clustering dependencies are unavailable: {exc}") from exc

    feature_cols = [
        "bbox_center_x",
        "bbox_center_y",
        "speed_mm_per_sec",
        "vx_mm",
        "vy_mm",
        "acceleration_mm_per_sec2",
        "distance_mm",
        "width_mm",
        "height_mm",
        "aspect_ratio",
        "area_mm2",
        "heading_deg",
    ]
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise AnalysisError(f"Cannot cluster; missing feature columns: {', '.join(missing)}")

    window_frames = max(int(round(float(fps))), 1)
    rolled = _rolling_behavior_features(df, feature_cols, window_frames)
    behavior_df = rolled.dropna()
    if behavior_df.empty:
        raise AnalysisError(
            "Rolling-window feature table is empty; use a longer video or lower FPS override."
        )

    X_scaled = StandardScaler().fit_transform(behavior_df)
    n_neighbors = (
        int(umap_neighbors) if umap_neighbors > 0 else min(50, max(2, len(behavior_df) - 1))
    )
    n_neighbors = min(max(2, n_neighbors), max(2, len(behavior_df) - 1))
    min_dist = min(max(float(umap_min_dist), 0.0), 1.0)
    embedding = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        spread=1,
        metric="euclidean",
        random_state=42,
        n_components=2,
    ).fit_transform(X_scaled)

    if hdbscan_min_cluster_size > 0:
        min_cluster_size = min(max(2, int(hdbscan_min_cluster_size)), max(2, len(behavior_df)))
    else:
        min_cluster_size = min(40, max(5, len(behavior_df) // 10))
    cluster_labels = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min(10, max(1, min_cluster_size // 2)),
        metric="euclidean",
        cluster_selection_epsilon=0.3,
        cluster_selection_method="leaf",
    ).fit_predict(embedding)

    out = df.copy()
    out.loc[behavior_df.index, "behavior_cluster"] = cluster_labels
    out.loc[behavior_df.index, "umap_x"] = embedding[:, 0]
    out.loc[behavior_df.index, "umap_y"] = embedding[:, 1]

    plt, sns = _setup_plotting()
    plot_df = (
        out.loc[behavior_df.index]
        .dropna(subset=["behavior_cluster", "umap_x", "umap_y"])
        .loc[lambda frame: frame["behavior_cluster"] != -1]
        .assign(behavior_cluster=lambda frame: frame["behavior_cluster"].astype(int))
    )
    paths: list[str] = []
    if not plot_df.empty:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.scatterplot(
            data=plot_df,
            x="umap_x",
            y="umap_y",
            hue="behavior_cluster",
            palette="tab10",
            s=5,
            linewidth=0,
            ax=ax,
        )
        ax.set_aspect("equal", "datalim")
        ax.set_title("Behavior Clusters (UMAP/HDBSCAN)")
        fig.tight_layout()
        path = output_dir / "behavior_clusters_umap.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path))
    return out, paths


def export_cluster_clips(
    df: pd.DataFrame,
    video_path: str,
    output_dir: Path,
    fps: float,
    clip_length_sec: float,
    samples_per_cluster: int,
) -> list[str]:
    if "behavior_cluster" not in df.columns or not video_path or not os.path.isfile(video_path):
        return []
    try:
        import cv2
    except Exception as exc:
        raise AnalysisError(f"OpenCV is required for cluster clip export: {exc}") from exc

    clip_dir = output_dir / "cluster_clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
    frames_per_clip = max(1, int(round(clip_length_sec * video_fps)))
    frame_count = int(df["frame_index"].max() + 1)
    paths: list[str] = []
    try:
        clusters = sorted(
            c for c in df["behavior_cluster"].dropna().astype(int).unique() if c != -1
        )
        for cluster_id in clusters:
            frames = (
                df.loc[df["behavior_cluster"] == cluster_id, "frame_index"]
                .dropna()
                .astype(int)
                .values
            )
            if len(frames) == 0:
                continue
            sample_indices = np.linspace(
                0, len(frames) - 1, num=min(samples_per_cluster, len(frames)), dtype=int
            )
            for clip_idx, frame_idx in enumerate(frames[sample_indices], start=1):
                start_frame = max(int(frame_idx), 0)
                end_frame = min(start_frame + frames_per_clip, frame_count)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                clip_path = clip_dir / f"cluster_{cluster_id:02d}_sample_{clip_idx:02d}.mp4"
                with _open_h264_video_writer(clip_path, video_fps, width, height) as writer:
                    while cap.get(cv2.CAP_PROP_POS_FRAMES) < end_frame:
                        raise_if_canceled()
                        ok, frame = cap.read()
                        if not ok:
                            break
                        writer.write(frame)
                paths.append(str(clip_path))
    finally:
        cap.release()
    return paths


def _run_analysis_workflow_unpublished(
    config: AnalysisConfig, progress_callback: ProgressCallback = None
) -> dict[str, Any]:
    if not config.detections_csv or not os.path.isfile(config.detections_csv):
        raise AnalysisError("Select a valid detections CSV.")
    if not config.output_dir:
        raise AnalysisError("Select an output directory.")

    total_steps = 8
    output_dir = Path(config.output_dir)

    _progress(progress_callback, 1, total_steps, "Loading detections CSV")
    raw = read_analysis_csv(config.detections_csv).dropna(axis=1, how="all")
    from segmentation_analysis_ops import (
        _run_segmentation_analysis_workflow_unpublished,
        is_segmentation_inference_csv,
    )

    detected_layer = LAYER_SEGMENTATION if is_segmentation_inference_csv(raw) else LAYER_KEYPOINTS
    if config.layer_id and config.layer_id != detected_layer:
        raise AnalysisError(
            f"The selected CSV contains {detected_layer} layer results, "
            f"but this analysis was opened for the {config.layer_id} layer."
        )
    if detected_layer == LAYER_SEGMENTATION:
        result = _run_segmentation_analysis_workflow_unpublished(
            config, progress_callback=progress_callback, raw=raw
        )
        result["layer_id"] = detected_layer
        if isinstance(result.get("summary"), dict):
            result["summary"]["layer_id"] = detected_layer
        return result

    from squeakpose.services.analysis_subjects import select_subject_rows

    _require_columns(raw, ["frame_index", "bbox_center_x", "bbox_center_y"])
    video_path = config.video_path.strip() or _first_existing_video_path(raw)
    fps = _infer_fps(raw, video_path, config.fps)
    raw = select_subject_rows(raw, config.subject_class)
    raw = select_pose_columns(raw, config.pose_columns_by_class.get(config.subject_class))
    scale = _mm_per_pixel(config)

    _progress(progress_callback, 2, total_steps, "Smoothing detection centers")
    _progress(progress_callback, 3, total_steps, "Computing per-track analysis features")
    features = compute_features(raw, fps, scale, config)
    rois = normalize_rois(config.rois)
    if rois:
        _progress(progress_callback, 4, total_steps, "Applying ROI annotations")
        features = assign_roi_labels(features, rois)
    else:
        _progress(progress_callback, 4, total_steps, "No ROI annotations selected")
    summary = summarize_features(features, fps, scale, source_frames=raw)
    summary["layer_id"] = LAYER_KEYPOINTS
    summary["motion_gap_policy"] = "No motion across missing frames or track changes."
    summary["tracks"] = [
        {
            "trajectory_id": str(identity),
            "observed_frames": int(group["frame_index"].nunique()),
            "total_distance_mm": float(group["distance_mm"].sum()),
        }
        for identity, group in features.groupby("trajectory_id", sort=False)
    ]
    summary["detections_csv"] = os.path.abspath(config.detections_csv)
    summary["video_path"] = os.path.abspath(video_path) if video_path else ""
    summary["roi_count"] = len(rois)
    summary["rois"] = rois

    roi_outputs: dict[str, Any] = {}
    if rois:
        roi_outputs = create_roi_outputs(features, output_dir, fps)
        summary["roi_summary"] = roi_outputs.get("roi_summary", [])

    _progress(progress_callback, 5, total_steps, "Writing feature table and summary")
    feature_csv = output_dir / "analysis_features.csv"
    summary_json = output_dir / "analysis_summary.json"
    features.to_csv(feature_csv, index=False)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    plot_paths: list[str] = []
    if config.make_plots:
        _progress(progress_callback, 6, total_steps, "Rendering plots")
        plot_paths = create_plots(features, output_dir / "plots", video_path=video_path, rois=rois)
    else:
        _progress(progress_callback, 6, total_steps, "Skipping plots")

    annotated_video = None
    if config.make_annotated_video:
        _progress(progress_callback, 7, total_steps, "Rendering annotated video")
        annotated_video = render_annotated_video(
            features, video_path, output_dir / "annotated_output.mp4", fps, rois=rois
        )
    else:
        _progress(progress_callback, 7, total_steps, "Skipping annotated video")

    cluster_plot_paths: list[str] = []
    cluster_clip_paths: list[str] = []
    if config.run_clustering:
        _progress(progress_callback, 8, total_steps, "Running behavior clustering")
        features, cluster_plot_paths = run_behavior_clustering(
            features,
            fps,
            output_dir / "plots",
            umap_neighbors=config.umap_neighbors,
            umap_min_dist=config.umap_min_dist,
            hdbscan_min_cluster_size=config.hdbscan_min_cluster_size,
        )
        features.to_csv(feature_csv, index=False)
        if config.export_cluster_clips:
            cluster_clip_paths = export_cluster_clips(
                features,
                video_path,
                output_dir,
                fps,
                config.cluster_clip_length_sec,
                config.samples_per_cluster,
            )
    else:
        _progress(progress_callback, 8, total_steps, "Analysis complete")

    return {
        "layer_id": LAYER_KEYPOINTS,
        "feature_csv": str(feature_csv),
        "summary_json": str(summary_json),
        "summary": summary,
        "plot_paths": plot_paths + roi_outputs.get("roi_plot_paths", []) + cluster_plot_paths,
        "annotated_video": annotated_video or "",
        "cluster_clip_paths": cluster_clip_paths,
        "output_dir": str(output_dir),
        "roi_summary_csv": roi_outputs.get("roi_summary_csv", ""),
        "roi_transition_csv": roi_outputs.get("roi_transition_csv", ""),
        "roi_summary": roi_outputs.get("roi_summary", []),
    }


def _write_center_distances(result: dict[str, Any]) -> None:
    """Enrich the published feature table without changing its instance rows."""
    from squeakpose.services.center_distances import add_center_distances

    path = Path(result["feature_csv"])
    features = read_analysis_csv(path)
    scale = result.get("summary", {}).get("mm_per_pixel")
    features = add_center_distances(features, float(scale) if scale is not None else None)
    features.to_csv(path, index=False)
    alias = path.parent / "analysis.csv"
    if alias.is_file() and alias != path:
        features.to_csv(alias, index=False)


def run_all_class_analysis(
    config: AnalysisConfig,
    *,
    input_paths: list[str],
    runner: Callable[[AnalysisConfig, ProgressCallback], dict[str, Any]],
    progress_callback: ProgressCallback = None,
) -> dict[str, Any]:
    """Publish one instance table, with class-grouped summaries and visual artifacts."""
    import hashlib
    import re

    from squeakpose.services.analysis_subjects import analysis_class_names

    classes = analysis_class_names(input_paths)
    if not classes:
        raise AnalysisError("No classes were found in the selected inference results.")
    output_dir = Path(config.output_dir)
    with (
        AnalysisOutputTransaction(output_dir) as staging_dir,
        tempfile.TemporaryDirectory(
            prefix="squeakpose-class-work-", dir=staging_dir.parent
        ) as workspace,
    ):
        features = []
        summaries = {}
        plot_paths = []
        clip_paths = []
        roi_rows = []
        transition_tables = []
        detections = None

        def copy_artifact(source: str, folder: str, prefix: str, index: int) -> str:
            source_path = Path(source)
            destination = staging_dir / folder / f"{prefix}_{index}_{source_path.name}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            return str(destination)

        for index, name in enumerate(classes):
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")[:50] or "class"
            digest = hashlib.sha256(name.encode()).hexdigest()[:8]
            prefix = f"{slug}-{digest}"
            class_config = replace(
                config,
                subject_class=name,
                all_classes=False,
                make_annotated_video=False,
                output_dir=str(Path(workspace) / prefix),
            )

            def progress(
                step: int, total: int, message: str, *, offset: int = index, label: str = name
            ) -> None:
                _progress(
                    progress_callback,
                    offset * 100 + int(step / max(total, 1) * 100),
                    len(classes) * 100 + 1,
                    f"{label}: {message}",
                )

            # Existing computations remain isolated by class; intermediate CSVs
            # are temporary and are never exposed as analysis outputs.
            result = runner(class_config, progress)
            summaries[name] = result["summary"]
            frame = read_analysis_csv(result["feature_csv"]).copy()
            frame["analysis_class"] = name
            for column in ("trajectory_id", "animal_id"):
                if column in frame:
                    values = frame[column].astype(str)
                    frame[column] = values.where(
                        values.str.startswith(name + ":"), name + ":" + values
                    )
            features.append(frame)
            plot_paths.extend(
                copy_artifact(path, "plots", prefix, n)
                for n, path in enumerate(result.get("plot_paths", []))
            )
            clip_paths.extend(
                copy_artifact(path, "cluster_clips", prefix, n)
                for n, path in enumerate(result.get("cluster_clip_paths", []))
            )
            roi_rows.extend(
                {**row, "analysis_class": name} for row in result.get("roi_summary", [])
            )
            if result.get("roi_transition_csv"):
                transitions = read_analysis_csv(result["roi_transition_csv"])
                transitions["analysis_class"] = name
                transition_tables.append(transitions)
            if detections is None and result.get("segmentation_detections_csv"):
                detections = read_analysis_csv(result["segmentation_detections_csv"])

        combined = pd.concat(features, ignore_index=True).sort_values(
            ["frame_index", "analysis_class"]
        )
        feature_path = staging_dir / "analysis_features.csv"
        combined.to_csv(feature_path, index=False)
        first = next(iter(summaries.values()))
        video_path = config.video_path or first.get("video_path", "")
        summary = {
            "analysis_kind": "all_classes",
            "layer_id": first.get("layer_id") or config.layer_id,
            "video_path": video_path,
            "classes": classes,
            "frames": int(combined["frame_index"].nunique()),
            "analysis_rows": int(len(combined)),
            "duration_s": max(item["duration_s"] for item in summaries.values()),
            "mm_per_pixel": first.get("mm_per_pixel"),
            "roi_count": len(config.rois),
            "rois": config.rois,
            "summaries_by_class": summaries,
        }
        summary_path = staging_dir / "analysis_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        detection_path = ""
        if detections is not None:
            if {"frame_index", "detection_index"}.issubset(combined):
                used = set(zip(combined["frame_index"], combined["detection_index"]))
                detections["is_primary_detection"] = [
                    (frame, det) in used
                    for frame, det in zip(detections["frame_index"], detections["detection_index"])
                ]
            detection_path = str(staging_dir / "segmentation_detections.csv")
            detections.to_csv(detection_path, index=False)
        roi_summary_path = ""
        roi_transition_path = ""
        if roi_rows:
            roi_summary_path = str(staging_dir / "roi_summary.csv")
            pd.DataFrame(roi_rows).to_csv(roi_summary_path, index=False)
        if transition_tables:
            roi_transition_path = str(staging_dir / "roi_transition_matrix.csv")
            pd.concat(transition_tables, ignore_index=True).to_csv(roi_transition_path, index=False)
        annotated_video = ""
        if config.make_annotated_video:
            fps = float(first.get("fps") or config.fps or 30)
            annotated_path = staging_dir / "annotated_output.mp4"
            if len(input_paths) > 1:
                from unified_analysis_ops import render_unified_annotated_video

                annotated_video = render_unified_annotated_video(
                    combined, video_path, annotated_path, fps, normalize_rois(config.rois)
                )
            elif summary["layer_id"] == LAYER_SEGMENTATION:
                from segmentation_analysis_ops import render_segmentation_annotated_video

                annotated_video = (
                    render_segmentation_annotated_video(
                        combined, video_path, annotated_path, fps, rois=config.rois
                    )
                    or ""
                )
            else:
                annotated_video = (
                    render_annotated_video(
                        combined, video_path, annotated_path, fps, rois=config.rois
                    )
                    or ""
                )
        aggregate = {
            "output_dir": str(staging_dir),
            "layer_id": summary["layer_id"],
            "feature_csv": str(feature_path),
            "summary_json": str(summary_path),
            "summary": summary,
            "segmentation_detections_csv": detection_path,
            "plot_paths": plot_paths,
            "annotated_video": annotated_video,
            "cluster_clip_paths": clip_paths,
            "roi_summary": roi_rows,
            "roi_summary_csv": roi_summary_path,
            "roi_transition_csv": roi_transition_path,
        }
        if len(input_paths) > 1:
            # Compatibility aliases for the existing combined-analysis readers.
            combined.to_csv(staging_dir / "analysis.csv", index=False)
            (staging_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
            )
            manifest = {
                "analysis_kind": "pose_and_segmentation",
                "analysis_scope": "all_classes",
                "video_path": video_path,
                "classes": classes,
                "summaries_by_class": summaries,
            }
            (staging_dir / "analysis_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
        _write_center_distances(aggregate)
        _progress(
            progress_callback, len(classes) * 100 + 1, len(classes) * 100 + 1, "Analysis complete"
        )
    return _published_analysis_result(aggregate, staging_dir=staging_dir, output_dir=output_dir)


def run_analysis_workflow(
    config: AnalysisConfig, progress_callback: ProgressCallback = None
) -> dict[str, Any]:
    """Run pose or segmentation analysis and publish its outputs on success."""
    if config.analyzes_all_classes:
        return run_all_class_analysis(
            config,
            input_paths=[config.detections_csv],
            runner=lambda selected, progress: run_analysis_workflow(selected, progress),
            progress_callback=progress_callback,
        )
    if not config.output_dir:
        raise AnalysisError("Select an output directory.")
    output_dir = Path(config.output_dir)
    with AnalysisOutputTransaction(output_dir) as staging_dir:
        staged_config = replace(config, output_dir=str(staging_dir))
        result = _run_analysis_workflow_unpublished(
            staged_config,
            progress_callback=progress_callback,
        )
        _write_center_distances(result)
    return _published_analysis_result(
        result,
        staging_dir=staging_dir,
        output_dir=output_dir,
    )
