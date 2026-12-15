"""Transfer saved segmentation geometry into project pose labels, one image at a time."""

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from squeakpose.annotation.models import BoundingBox
from squeakpose.annotation.segmentation import polygon_bounds
from squeakpose.annotation.serialization import (
    parse_pose_label_line,
    parse_segmentation_label_line,
    pose_annotation_to_line,
)
from squeakpose.project.paths import ProjectPaths
from squeakpose.project.safety import require_path_within_project
from squeakpose.services.dataset_ops import list_image_files, list_label_files
from squeakpose.services.frame_annotations import SegmentationBoxTransferPlan
from squeakpose.services.segmentation_transfer import plan_box_assignments


@dataclass(frozen=True)
class TransferFrame:
    image: Path
    masks: Path
    pose: Path


def find_transfer_frames(paths: ProjectPaths) -> tuple[list[TransferFrame], list[str]]:
    for directory in (
        paths.images_all,
        paths.images_to_label,
        paths.labels_all,
        paths.labels_seg_all,
    ):
        require_path_within_project(paths.root, directory)
    images: dict[str, dict[str, Path]] = defaultdict(dict)
    for directory in (paths.images_all, paths.images_to_label):
        for name in list_image_files(directory):
            images[Path(name).stem.casefold()].setdefault(name, Path(directory, name))

    def labels(directory: str) -> dict[str, list[Path]]:
        result: dict[str, list[Path]] = defaultdict(list)
        for name in list_label_files(directory):
            result[Path(name).stem.casefold()].append(Path(directory, name))
        return result

    poses = labels(paths.labels_all)
    frames = []
    issues = []
    for stem, masks in sorted(labels(paths.labels_seg_all).items()):
        candidates = images.get(stem, {})
        if not candidates:
            issues.append(f"{masks[0].name} — no project image found")
            continue
        if len(candidates) != 1 or len(masks) != 1 or len(poses[stem]) > 1:
            issues.append(f"{masks[0].name} — multiple files share this image name")
            continue
        image = next(iter(candidates.values()))
        pose = Path(paths.labels_all, image.stem + ".txt")
        if poses[stem] and not pose.exists():
            issues.append(f"{image.name} — existing keypoint label has a different filename case")
            continue
        frames.append(TransferFrame(image, masks[0], pose))
    return frames, issues


@dataclass(frozen=True)
class TransferredBoxes:
    text: str
    entries: list[dict[str, Any]]
    count: int


def _label_rows(text: str, layer: str) -> Iterator[tuple[int, int, str]]:
    for number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        try:
            numeric = [float(value) for value in parts[1:]]
            if layer == "Segmentation":
                valid = (
                    len(numeric) >= 6
                    and len(numeric) % 2 == 0
                    and all(0 <= value <= 1 for value in numeric)
                )
            else:
                valid = (
                    len(numeric) >= 4
                    and (len(numeric) - 4) % 3 == 0
                    and all(0 <= value <= 1 for value in numeric[:4])
                    and min(numeric[2:4]) > 0
                    and all(
                        0 <= x <= 1 and 0 <= y <= 1 and v in (0, 1, 2)
                        for x, y, v in zip(numeric[4::3], numeric[5::3], numeric[6::3])
                    )
                )
            cid = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"{layer} label row {number} is invalid.") from exc
        if not valid:
            raise ValueError(f"{layer} label row {number} is invalid.")
        yield number, cid, raw


def transfer_frame_boxes(
    mask_text: str,
    pose_text: str,
    *,
    pose_classes: list[str],
    segmentation_classes: list[str],
    keypoint_names: list[str],
    class_keypoints: list[list[str]],
    width: int,
    height: int,
    resolve_class: Callable[[str], int],
    review: Callable[
        [list[dict[str, Any]], list[SegmentationBoxTransferPlan], tuple[int, ...]], Sequence[int]
    ],
) -> TransferredBoxes:
    """Keep existing keypoint tokens verbatim. New project boxes have no placed points."""
    groups: dict[int, list[SegmentationBoxTransferPlan]] = defaultdict(list)
    for number, source, raw in _label_rows(mask_text, "Segmentation"):
        mask = parse_segmentation_label_line(
            raw, classes_count=len(segmentation_classes), img_w=width, img_h=height
        )
        bounds = polygon_bounds(mask["segments"]) if mask else None
        if mask is None or bounds is None:
            raise ValueError(
                f"Segmentation label row {number} has an unknown class or unusable polygon."
            )
        target = resolve_class(segmentation_classes[source])
        if not 0 <= target < len(pose_classes):
            raise ValueError(f"No keypoint class chosen for '{segmentation_classes[source]}'.")
        groups[target].append(
            SegmentationBoxTransferPlan(
                target,
                source,
                pose_classes[target],
                BoundingBox(*bounds, class_id=target),
                tuple(mask["segments"]),
            )
        )

    rows: list[str] = []
    entries: list[dict[str, Any]] = []
    by_class: dict[int, list[int]] = defaultdict(list)
    for number, cid, raw in _label_rows(pose_text, "Keypoints"):
        entry, _ = parse_pose_label_line(
            raw,
            classes_count=len(pose_classes),
            canonical_names=keypoint_names,
            class_keypoint_lookup=class_keypoints,
            img_w=width,
            img_h=height,
        )
        if entry is None:
            raise ValueError(f"Keypoints label row {number} has an unknown class or invalid box.")
        by_class[cid].append(len(rows))
        rows.append(raw)
        entries.append(entry)

    for cid, plans in groups.items():
        indices = by_class[cid]
        targets = [entries[index] for index in indices]
        matched: dict[int, int] = {}
        if targets:
            proposal = plan_box_assignments(targets, plans, allow_unpaired=True)
            assignments = (
                review(targets, plans, proposal.assignments)
                if proposal.requires_review
                else proposal.assignments
            )
            matched = {
                mask: row for mask, row in zip(assignments, indices, strict=True) if mask >= 0
            }
            if len(matched) != sum(mask >= 0 for mask in assignments) or any(
                mask >= len(plans) or mask < -1 for mask in assignments
            ):
                raise ValueError(
                    "Invalid pairing between segmentation masks and keypoint instances."
                )
        for index, plan in enumerate(plans):
            box = plan.box
            new_box = {"x": box.x, "y": box.y, "w": box.w, "h": box.h}
            entry = {"class_id": cid, "bbox": new_box, "keypoints": []}
            header = pose_annotation_to_line(entry, kp_names=[], img_w=width, img_h=height)
            if index in matched:
                row = matched[index]
                entries[row]["bbox"] = new_box
                suffix = rows[row].split(maxsplit=5)[5:]
                rows[row] = " ".join([header, *suffix])
            else:
                rows.append(header)
                entries.append(entry)
    return TransferredBoxes("\n".join(rows) + "\n", entries, sum(map(len, groups.values())))
