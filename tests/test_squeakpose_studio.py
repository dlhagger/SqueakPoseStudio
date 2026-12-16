import json
import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from squeakpose.annotation.documents import PoseAnnotationDocument, PoseDocumentSnapshot
from squeakpose.services.frame_annotations import (
    build_pose_save_request,
    load_pose_document,
    load_segmentation_document,
)

_OPTIONAL_STUDIO_IMPORT_MODULES = {"PyQt6", "cv2", "numpy", "torch", "ultralytics", "yaml"}


def _is_optional_studio_import_error(exc: Exception) -> bool:
    if isinstance(exc, ModuleNotFoundError):
        name = (getattr(exc, "name", "") or "").split(".", 1)[0]
        return name in _OPTIONAL_STUDIO_IMPORT_MODULES
    if isinstance(exc, ImportError):
        msg = str(exc)
        return any(mod in msg for mod in _OPTIONAL_STUDIO_IMPORT_MODULES)
    return False


try:
    from squeakpose_studio import (
        WORKFLOW_POSE,
        WORKFLOW_SEG,
        LabelingApp,
        VideoReviewDialog,
        _discover_distillation_exports,
        _distillation_export_search_roots,
        _distillation_sample_count,
        _ensure_project_structure,
        _project_paths,
        _retain_main_window,
    )

    _STUDIO_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment-dependent import gate
    if not _is_optional_studio_import_error(exc):
        raise
    LabelingApp = None
    VideoReviewDialog = None
    _discover_distillation_exports = None
    _distillation_export_search_roots = None
    _distillation_sample_count = None
    _ensure_project_structure = None
    _project_paths = None
    _retain_main_window = None
    WORKFLOW_POSE = "pose"
    WORKFLOW_SEG = "segmentation"
    _STUDIO_IMPORT_ERROR = exc


class _EmptyBoxes:
    def __len__(self):
        return 0


class _Results:
    def __init__(self, boxes):
        self.boxes = boxes


class _CacheDummy:
    def __init__(
        self,
        video_path: str,
        model_path: str,
        workflow: str,
        *,
        project_root: str | None = None,
    ):
        self.path = video_path
        self.project_root = os.path.abspath(project_root or os.path.dirname(video_path))
        self.model_path = model_path
        self.workflow = workflow
        self.preds = {}

    def _cache_path(self):
        path = VideoReviewDialog._cache_path(self)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def _video_signature(self):
        return {
            "path": os.path.abspath(self.path),
            "size": int(os.path.getsize(self.path)),
            "mtime": float(os.path.getmtime(self.path)),
            "total": 10,
            "fps": 30.0,
        }


class _FakeLabel:
    def __init__(self):
        self.text = ""

    def setText(self, text: str):
        self.text = text


class _FakeCombo:
    def __init__(self):
        self.minimum_contents_length = None

    def setMinimumContentsLength(self, value: int):
        self.minimum_contents_length = value


@unittest.skipIf(
    VideoReviewDialog is None, f"squeakpose_studio import unavailable: {_STUDIO_IMPORT_ERROR}"
)
class StudioVideoReviewTests(unittest.TestCase):
    def test_annotation_load_wrappers_delegate_to_typed_file_service(self):
        with TemporaryDirectory() as tmp:
            pose_path = os.path.join(tmp, "pose.txt")
            with open(pose_path, "w", encoding="utf-8") as handle:
                handle.write("0 0.5 0.5 0.4 0.4 0.2 0.3 2\n")
            segmentation_path = os.path.join(tmp, "segmentation.txt")
            with open(segmentation_path, "w", encoding="utf-8") as handle:
                handle.write("0 0.1 0.1 0.8 0.1 0.5 0.8\n")

            class LoadDummy:
                classes = ["mouse"]
                kp_names = ["nose"]
                img_w = 100
                img_h = 50
                segmentation = False

                def _is_seg_workflow(self):
                    return self.segmentation

                def _kp_names_for_index(self, _class_id):
                    return ["nose"]

                def _load_seg_annotations_from_file(self, label_file):
                    return LabelingApp._load_seg_annotations_from_file(self, label_file)

            app = LoadDummy()
            with patch(
                "squeakpose.ui.main_window.load_pose_document",
                wraps=load_pose_document,
            ) as pose_loader:
                pose_entries = LabelingApp._load_annotations_from_file(app, pose_path)

            app.segmentation = True
            with patch(
                "squeakpose.ui.main_window.load_segmentation_document",
                wraps=load_segmentation_document,
            ) as segmentation_loader:
                segmentation_entries = LabelingApp._load_annotations_from_file(
                    app, segmentation_path
                )

        pose_loader.assert_called_once()
        segmentation_loader.assert_called_once()
        self.assertEqual(pose_entries[0]["keypoints"][0]["name"], "nose")
        self.assertEqual(len(segmentation_entries[0]["segments"]), 3)

    def test_retain_main_window_stores_reference_on_qapplication(self):
        fake_app = type("FakeApp", (), {})()
        marker = object()

        with patch("squeakpose.ui.main_window._qt_app_instance", return_value=fake_app):
            _retain_main_window(marker)

        self.assertIs(fake_app._squeakpose_main_window, marker)

    def test_corrupt_project_metadata_is_preserved_before_recovery(self):
        with TemporaryDirectory() as tmp:
            meta_path = os.path.join(tmp, "squeakpose_project.json")
            with open(meta_path, "w", encoding="utf-8") as fh:
                fh.write("{not valid json")
            app = LabelingApp.__new__(LabelingApp)
            app.project_root = tmp
            app._project_meta_recovery = None

            payload = LabelingApp._read_project_meta(app)

            self.assertEqual(payload, {})
            self.assertFalse(os.path.exists(meta_path))
            backups = [
                name for name in os.listdir(tmp) if name.startswith("squeakpose_project.corrupt-")
            ]
            self.assertEqual(len(backups), 1)
            self.assertIsNotNone(app._project_meta_recovery)

    def test_unreadable_text_schema_is_preserved_before_defaults_are_written(self):
        with TemporaryDirectory() as tmp:
            classes_path = os.path.join(tmp, "classes.txt")
            keypoints_path = os.path.join(tmp, "keypoints.txt")
            with open(classes_path, "wb") as fh:
                fh.write(b"mouse\n\xff")
            with open(keypoints_path, "w", encoding="utf-8") as fh:
                fh.write("nose\ntail\n")

            app = LabelingApp.__new__(LabelingApp)
            app._schema_recoveries = []
            classes, keypoints, created = LabelingApp._ensure_label_files(
                app,
                classes_path,
                keypoints_path,
            )

            self.assertTrue(created)
            self.assertEqual(classes, ["mouse"])
            self.assertEqual(keypoints, ["nose", "tail"])
            self.assertEqual(len(app._schema_recoveries), 1)
            original, backup, error = app._schema_recoveries[0]
            self.assertEqual(original, classes_path)
            self.assertTrue(os.path.isfile(backup))
            self.assertIn("decode", error.lower())
            with open(backup, "rb") as fh:
                self.assertEqual(fh.read(), b"mouse\n\xff")
            with open(classes_path, "r", encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "mouse\n")

    def test_invalid_class_keypoint_map_is_preserved_before_recovery(self):
        with TemporaryDirectory() as tmp:
            mapping_path = os.path.join(tmp, "class_keypoints.json")
            with open(mapping_path, "w", encoding="utf-8") as fh:
                fh.write("{not valid json")

            app = LabelingApp.__new__(LabelingApp)
            app._schema_recoveries = []
            app.class_keypoints_path = mapping_path
            app.classes = ["mouse"]
            app.kp_names = ["nose", "tail"]

            recovered = LabelingApp._load_class_keypoints(app)
            app.class_keypoints = recovered
            LabelingApp._save_class_keypoints(app)

            self.assertEqual(recovered, {"mouse": ["nose", "tail"]})
            self.assertEqual(len(app._schema_recoveries), 1)
            _, backup, _ = app._schema_recoveries[0]
            with open(backup, "r", encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "{not valid json")
            with open(mapping_path, "r", encoding="utf-8") as fh:
                self.assertEqual(
                    json.load(fh),
                    {"mouse": ["nose", "tail"]},
                )

    def test_prediction_payload_rejects_a_mismatched_declared_layer(self):
        errors = []
        cleaned = []
        app = type("PredictionApplyDummy", (), {})()
        app.active_layer = "keypoints"
        app.images = ["current.png"]
        app.current_idx = 0
        app.project_root = "/tmp/project"
        app._cleanup_prediction_depth_staging = lambda: cleaned.append(True)
        app._on_predict_error = errors.append

        LabelingApp._apply_prediction_payload(
            app,
            {
                "layer_id": "segmentation",
                "workflow": "segmentation",
                "detections": [],
            },
        )

        self.assertEqual(cleaned, [True])
        self.assertEqual(len(errors), 1)
        self.assertIn("does not match", errors[0])

    def test_depth_prediction_application_commits_all_staged_outputs(self):
        with TemporaryDirectory() as tmp:
            staged = {
                "map": os.path.join(tmp, ".frame.npy.tmp"),
                "preview": os.path.join(tmp, ".frame_depth.png.tmp"),
                "metadata": os.path.join(tmp, ".frame_depth.json.tmp"),
            }
            final = {
                "map": os.path.join(tmp, "frame.npy"),
                "preview": os.path.join(tmp, "frame_depth.png"),
                "metadata": os.path.join(tmp, "frame_depth.json"),
            }
            for key, path in staged.items():
                with open(path, "wb") as handle:
                    handle.write(key.encode("utf-8"))

            calls = []
            statuses = []
            app = type("DepthPredictionApplyDummy", (), {})()
            app.active_layer = "depth"
            app._prediction_depth_targets = {
                **{f"staged_{key}": path for key, path in staged.items()},
                **{f"final_{key}": path for key, path in final.items()},
            }
            app._clear_depth_probes = lambda: calls.append("clear")
            app.load_image = lambda: calls.append("load")
            app._update_progress_label = lambda: calls.append("progress")
            app.update_status_bar = statuses.append

            LabelingApp._apply_prediction_payload(
                app,
                {
                    "ok": True,
                    "layer_id": "depth",
                    "workflow": "depth",
                    "depth_metadata": {"median_depth": 1.2345},
                },
            )

            self.assertIsNone(app._prediction_depth_targets)
            self.assertEqual(calls, ["clear", "load", "progress"])
            self.assertIn("1.234 m", statuses[-1])
            for key, path in final.items():
                self.assertTrue(os.path.isfile(path))
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(), key.encode("utf-8"))
                self.assertFalse(os.path.exists(staged[key]))

    def test_video_reviewer_opens_from_depth_without_models(self):
        app = type("ReviewerDummy", (), {})()
        app.active_layer = "depth"
        app.layer_model_paths = {
            "keypoints": "",
            "segmentation": "",
            "depth": "yolo26n-depth.pt",
        }
        app.pose_classes = ["mouse"]
        app.pose_kp_names = ["nose"]
        app.pose_class_keypoints = {"mouse": ["nose"]}
        app.seg_classes = ["mouse"]
        app._device = "cpu"

        with (
            patch("squeakpose.ui.main_window._cv2", object()),
            patch("squeakpose.ui.main_window.VideoReviewDialog") as dialog_cls,
        ):
            LabelingApp.open_video_reviewer(app)

        dialog_cls.assert_called_once()
        _args, kwargs = dialog_cls.call_args
        self.assertEqual(kwargs["layer_id"], "keypoints")
        self.assertEqual(
            kwargs["model_paths"],
            {"keypoints": "", "segmentation": ""},
        )
        dialog_cls.return_value.exec.assert_called_once()

    def test_sync_canonical_keypoints_appends_class_map_names(self):
        with TemporaryDirectory() as tmp:
            keypoint_file = os.path.join(tmp, "keypoints.txt")
            app = LabelingApp.__new__(LabelingApp)
            app.kp_names = ["nose", "head", "left_ear", "right_ear", "back", "tail_base"]
            app.classes = ["mouse"]
            app.class_keypoints = {
                "mouse": [
                    "nose",
                    "head",
                    "left_ear",
                    "right_ear",
                    "back",
                    "tail_base",
                    "mid_back",
                    "hip",
                    "tail_mid",
                    "tail_tip",
                ]
            }
            app.keypoint_file = keypoint_file

            changed = LabelingApp._sync_canonical_keypoints_from_class_map(app)

            self.assertTrue(changed)
            self.assertEqual(app.kp_names, app.class_keypoints["mouse"])
            with open(keypoint_file, "r", encoding="utf-8") as f:
                self.assertEqual(
                    [line.strip() for line in f if line.strip()], app.class_keypoints["mouse"]
                )

    def test_cache_validation_rejects_workflow_mismatch(self):
        with TemporaryDirectory() as tmp:
            video_path = os.path.join(tmp, "sample.mp4")
            with open(video_path, "wb") as f:
                f.write(b"fake-video-bytes")

            dummy = _CacheDummy(video_path=video_path, model_path="model.pt", workflow=WORKFLOW_SEG)
            sig = dummy._video_signature()
            payload = {
                "meta": {
                    "video": sig,
                    "model_path": "model.pt",
                    "workflow": WORKFLOW_POSE,
                },
                "preds": {"4": {"ok": True, "conf": 0.7}},
            }
            with open(dummy._cache_path(), "w", encoding="utf-8") as f:
                json.dump(payload, f)

            ok = VideoReviewDialog._load_cache_if_valid(dummy)
            self.assertFalse(ok)
            self.assertEqual(dummy.preds, {})

    def test_cache_validation_accepts_matching_workflow(self):
        with TemporaryDirectory() as tmp:
            video_path = os.path.join(tmp, "sample.mp4")
            with open(video_path, "wb") as f:
                f.write(b"fake-video-bytes")

            dummy = _CacheDummy(video_path=video_path, model_path="model.pt", workflow=WORKFLOW_SEG)
            sig = dummy._video_signature()
            payload = {
                "meta": {
                    "instance_format": 2,
                    "video": sig,
                    "model_path": "model.pt",
                    "workflow": WORKFLOW_SEG,
                },
                "preds": {
                    "2": {"ok": True, "conf": 0.8},
                    "5": {"ok": True, "conf": 0.9},
                },
            }
            with open(dummy._cache_path(), "w", encoding="utf-8") as f:
                json.dump(payload, f)

            ok = VideoReviewDialog._load_cache_if_valid(dummy)
            self.assertTrue(ok)
            self.assertEqual(sorted(dummy.preds.keys()), [2, 5])

    def test_cache_validation_accepts_matching_project_models(self):
        with TemporaryDirectory() as tmp:
            video_path = os.path.join(tmp, "sample.mp4")
            with open(video_path, "wb") as f:
                f.write(b"fake-video-bytes")

            dummy = _CacheDummy(
                video_path=video_path,
                model_path="seg.pt",
                workflow=WORKFLOW_SEG,
            )
            dummy.layer_id = "segmentation"
            dummy.review_layers = ["segmentation", "keypoints"]
            dummy.model_paths = {
                "segmentation": "seg.pt",
                "keypoints": "pose.pt",
            }
            dummy.preds_by_layer = {
                "segmentation": {},
                "keypoints": {},
            }
            payload = {
                "meta": {
                    "instance_format": 2,
                    "video": dummy._video_signature(),
                    "model_paths": dict(dummy.model_paths),
                },
                "preds_by_layer": {
                    "segmentation": {"2": {"ok": True}},
                    "keypoints": {"5": {"ok": True}},
                },
            }
            with open(dummy._cache_path(), "w", encoding="utf-8") as f:
                json.dump(payload, f)

            ok = VideoReviewDialog._load_cache_if_valid(dummy)

            self.assertTrue(ok)
            self.assertEqual(sorted(dummy.preds_by_layer["segmentation"]), [2])
            self.assertEqual(sorted(dummy.preds_by_layer["keypoints"]), [5])

    def test_cache_validation_rejects_changed_project_model(self):
        with TemporaryDirectory() as tmp:
            video_path = os.path.join(tmp, "sample.mp4")
            with open(video_path, "wb") as f:
                f.write(b"fake-video-bytes")

            dummy = _CacheDummy(
                video_path=video_path,
                model_path="seg-new.pt",
                workflow=WORKFLOW_SEG,
            )
            dummy.layer_id = "segmentation"
            dummy.review_layers = ["segmentation", "keypoints"]
            dummy.model_paths = {
                "segmentation": "seg-new.pt",
                "keypoints": "pose.pt",
            }
            dummy.preds_by_layer = {
                "segmentation": {},
                "keypoints": {},
            }
            payload = {
                "meta": {
                    "video": dummy._video_signature(),
                    "model_paths": {
                        "segmentation": "seg-old.pt",
                        "keypoints": "pose.pt",
                    },
                },
                "preds_by_layer": {
                    "segmentation": {"2": {"ok": True}},
                    "keypoints": {"5": {"ok": True}},
                },
            }
            with open(dummy._cache_path(), "w", encoding="utf-8") as f:
                json.dump(payload, f)

            ok = VideoReviewDialog._load_cache_if_valid(dummy)

            self.assertFalse(ok)

    def test_video_cache_is_written_inside_project_not_beside_external_video(self):
        with TemporaryDirectory() as project, TemporaryDirectory() as outside:
            video_path = os.path.join(outside, "sample.mp4")
            with open(video_path, "wb") as handle:
                handle.write(b"fake-video-bytes")
            dummy = _CacheDummy(
                video_path,
                "model.pt",
                WORKFLOW_SEG,
                project_root=project,
            )
            dummy.preds_by_layer = {"segmentation": {2: {"ok": True}}}

            VideoReviewDialog._save_cache(dummy, {"video": dummy._video_signature()})

            cache_path = dummy._cache_path()
            self.assertTrue(os.path.isfile(cache_path))
            self.assertEqual(os.path.commonpath((project, cache_path)), project)
            self.assertFalse(os.path.exists(video_path + ".sqp_preds.json"))

    def test_invalid_multilayer_cache_does_not_partially_mutate_predictions(self):
        with TemporaryDirectory() as tmp:
            video_path = os.path.join(tmp, "sample.mp4")
            with open(video_path, "wb") as handle:
                handle.write(b"fake-video-bytes")
            dummy = _CacheDummy(video_path, "seg.pt", WORKFLOW_SEG)
            dummy.layer_id = "segmentation"
            dummy.review_layers = ["segmentation", "keypoints"]
            dummy.model_paths = {"segmentation": "seg.pt", "keypoints": "pose.pt"}
            dummy.preds_by_layer = {"segmentation": {}, "keypoints": {}}
            payload = {
                "meta": {
                    "video": dummy._video_signature(),
                    "model_paths": dict(dummy.model_paths),
                },
                "preds_by_layer": {
                    "segmentation": {"2": {"ok": True}},
                    "keypoints": {"not-an-index": {"ok": True}},
                },
            }
            with open(dummy._cache_path(), "w", encoding="utf-8") as handle:
                json.dump(payload, handle)

            self.assertFalse(VideoReviewDialog._load_cache_if_valid(dummy))
            self.assertEqual(dummy.preds_by_layer, {"segmentation": {}, "keypoints": {}})

    def test_video_cache_rejects_project_cache_symlink_outside_project(self):
        with TemporaryDirectory() as project, TemporaryDirectory() as outside:
            video_path = os.path.join(outside, "sample.mp4")
            with open(video_path, "wb") as handle:
                handle.write(b"fake-video-bytes")
            try:
                os.symlink(outside, os.path.join(project, "cache"))
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            dummy = _CacheDummy(
                video_path,
                "model.pt",
                WORKFLOW_SEG,
                project_root=project,
            )
            dummy.preds_by_layer = {"segmentation": {2: {"ok": True}}}

            with self.assertLogs("squeakpose.ui.video_reviewer", level="WARNING"):
                VideoReviewDialog._save_cache(dummy, {"video": dummy._video_signature()})

            self.assertEqual(os.listdir(outside), ["sample.mp4"])

    def test_backup_label_dir_copies_existing_labels(self):
        with TemporaryDirectory() as tmp:
            labels_dir = os.path.join(tmp, "labels_all")
            os.makedirs(labels_dir, exist_ok=True)
            label_path = os.path.join(labels_dir, "frame001.txt")
            with open(label_path, "w", encoding="utf-8") as f:
                f.write("0 0.5 0.5 0.2 0.2\n")

            app = LabelingApp.__new__(LabelingApp)
            backup_dir = LabelingApp._backup_label_dir(app, labels_dir)

            self.assertTrue(os.path.isdir(backup_dir))
            self.assertTrue(os.path.basename(backup_dir).startswith("labels_all_backup_"))
            copied_path = os.path.join(backup_dir, "frame001.txt")
            with open(copied_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "0 0.5 0.5 0.2 0.2\n")

    def test_delete_image_files_removes_queue_source_and_exported_copies(self):
        with TemporaryDirectory() as tmp:
            frame = "frame001.jpg"
            app = LabelingApp.__new__(LabelingApp)
            app.project_root = tmp
            app.image_dir_queue = os.path.join(tmp, "images_to_label")
            app.image_dir_all = os.path.join(tmp, "images_all")
            app.pose_label_dir = os.path.join(tmp, "labels_all")
            app.seg_label_dir = os.path.join(tmp, "labels_seg_all")
            app.active_image_dir = app.image_dir_queue

            paths = [
                os.path.join(app.image_dir_queue, frame),
                os.path.join(app.image_dir_all, frame),
                os.path.join(app.pose_label_dir, "frame001.txt"),
                os.path.join(app.seg_label_dir, "frame001.txt"),
                os.path.join(tmp, "annotations", "frame001_annotated.png"),
                os.path.join(tmp, "datasets", "pose", "images", "train", frame),
                os.path.join(tmp, "datasets", "pose", "labels", "train", "frame001.txt"),
                os.path.join(tmp, "datasets", "segment", "images", "val", frame),
                os.path.join(tmp, "datasets", "detect", "labels", "val", "frame001.txt"),
            ]
            for path in paths:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(b"data")

            deletion_plan = LabelingApp._image_deletion_plan(app, frame)
            removed, errors = LabelingApp._delete_planned_image_files(app, deletion_plan.paths)

            self.assertEqual(errors, [])
            for path in paths:
                self.assertFalse(os.path.exists(path), path)
            self.assertEqual(set(removed), set(paths))

    def test_delete_image_blocks_when_another_extension_shares_the_stem(self):
        with TemporaryDirectory() as tmp:
            queue = os.path.join(tmp, "images_to_label")
            images_all = os.path.join(tmp, "images_all")
            os.makedirs(queue)
            os.makedirs(images_all)
            with open(os.path.join(queue, "frame001.jpg"), "wb") as fh:
                fh.write(b"queue")
            with open(os.path.join(images_all, "frame001.png"), "wb") as fh:
                fh.write(b"stored")

            class DeleteDummy:
                images = ["frame001.jpg"]
                current_idx = 0
                image_dir_queue = queue
                image_dir_all = images_all

            app = DeleteDummy()
            with (
                patch("squeakpose.ui.main_window.QMessageBox.warning") as warning,
                patch("squeakpose.ui.main_window.QMessageBox.question") as question,
            ):
                LabelingApp.delete_current_image(app)

            warning.assert_called_once()
            question.assert_not_called()
            self.assertTrue(os.path.exists(os.path.join(queue, "frame001.jpg")))
            self.assertTrue(os.path.exists(os.path.join(images_all, "frame001.png")))

    def test_save_labels_keeps_existing_files_when_transaction_fails(self):
        with TemporaryDirectory() as tmp:
            queue = os.path.join(tmp, "images_to_label")
            images_all = os.path.join(tmp, "images_all")
            labels = os.path.join(tmp, "labels_all")
            annotations = os.path.join(tmp, "annotations")
            for directory in (queue, images_all, labels, annotations):
                os.makedirs(directory)

            source_path = os.path.join(queue, "frame001.jpg")
            image_path = os.path.join(images_all, "frame001.jpg")
            label_path = os.path.join(labels, "frame001.txt")
            overlay_path = os.path.join(annotations, "frame001_annotated.png")
            with open(source_path, "wb") as fh:
                fh.write(b"new-image")
            with open(image_path, "wb") as fh:
                fh.write(b"old-image")
            with open(label_path, "w", encoding="utf-8") as fh:
                fh.write("old-label\n")
            with open(overlay_path, "wb") as fh:
                fh.write(b"old-overlay")

            class SaveDummy:
                def _is_seg_workflow(self):
                    return False

                def _is_pose_workflow(self):
                    return True

                def _cache_active_annotation(self):
                    return True

                def _annotation_entry_to_line(self, _entry):
                    return "0 0.5 0.5 0.2 0.2"

                def _render_overlay_from_cache(self, path):
                    with open(path, "wb") as fh:
                        fh.write(b"new-overlay")
                    return True

                def _update_progress_label(self):
                    raise AssertionError("failed save must not update progress")

            app = SaveDummy()
            app.images = ["frame001.jpg"]
            app.current_idx = 0
            app.project_root = tmp
            app.label_dir = labels
            app.classes = ["mouse"]
            app.kp_names = []
            app.img_w = 100
            app.img_h = 100
            app.annotation_cache = PoseAnnotationDocument(
                {
                    0: {
                        "bbox": {"x": 40.0, "y": 40.0, "w": 20.0, "h": 20.0},
                        "keypoints": [],
                    }
                }
            )
            app.current_image_path = source_path
            app.active_image_dir = queue
            app.image_dir_queue = queue
            app.image_dir_all = images_all

            with (
                patch(
                    "squeakpose.ui.main_window.commit_staged_paths",
                    side_effect=OSError("injected failure"),
                ),
                patch(
                    "squeakpose.ui.main_window.build_pose_save_request",
                    wraps=build_pose_save_request,
                ) as build_request,
                patch("squeakpose.ui.main_window.QMessageBox.warning"),
            ):
                saved = LabelingApp.save_labels(app)

            self.assertFalse(saved)
            build_request.assert_called_once()
            self.assertIsInstance(build_request.call_args.args[0], PoseDocumentSnapshot)
            with open(image_path, "rb") as fh:
                self.assertEqual(fh.read(), b"old-image")
            with open(label_path, "r", encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "old-label\n")
            with open(overlay_path, "rb") as fh:
                self.assertEqual(fh.read(), b"old-overlay")

    def test_complete_does_not_advance_after_failed_save(self):
        class CompleteDummy:
            images = ["frame001.jpg", "frame002.jpg"]
            current_idx = 0

            def _is_seg_workflow(self):
                return False

            def _is_fully_labeled(self):
                return True

            def save_labels(self):
                return False

            def _find_next_unlabeled(self, _start):
                raise AssertionError("failed save must not search for the next image")

        app = CompleteDummy()
        LabelingApp.complete_and_next_unlabeled(app)
        self.assertEqual(app.current_idx, 0)

    def test_schema_state_is_unchanged_when_transaction_fails(self):
        with TemporaryDirectory() as tmp:

            class SchemaDummy:
                def _schema_is_locked(self):
                    return False

                def _confirm_schema_reload(self):
                    return True

            app = SchemaDummy()
            app.classes = ["mouse"]
            app.kp_names = ["nose"]
            app.class_keypoints = {"mouse": ["nose"]}
            app.class_file = os.path.join(tmp, "classes.txt")
            app.keypoint_file = os.path.join(tmp, "keypoints.txt")
            app.class_keypoints_path = os.path.join(tmp, "class_keypoints.json")

            with (
                patch(
                    "squeakpose.ui.main_window.atomic_write_text_files",
                    side_effect=OSError("disk full"),
                ),
                patch("squeakpose.ui.main_window.QMessageBox.warning"),
            ):
                changed = LabelingApp._apply_class_manager_results(
                    app,
                    ["mouse", "rat"],
                    ["nose", "tail"],
                    {"mouse": ["nose"], "rat": ["tail"]},
                )

            self.assertFalse(changed)
            self.assertEqual(app.classes, ["mouse"])
            self.assertEqual(app.kp_names, ["nose"])
            self.assertEqual(app.class_keypoints, {"mouse": ["nose"]})

    def test_class_manager_results_sync_layer_mirrors_and_selection(self):
        with TemporaryDirectory() as tmp:

            class SelectorStub:
                def __init__(self, items):
                    self.items = list(items)
                    self.index = 0
                    self.minimum_contents_length = None

                def currentText(self):
                    return self.items[self.index] if 0 <= self.index < len(self.items) else ""

                def currentIndex(self):
                    return self.index

                def setCurrentIndex(self, index):
                    self.index = index

                def clear(self):
                    self.items = []
                    self.index = -1

                def addItems(self, names):
                    self.items.extend(names)

                def blockSignals(self, _blocked):
                    return None

                def setMinimumContentsLength(self, value):
                    self.minimum_contents_length = value

            class SchemaDummy:
                active_layer = "keypoints"
                _persist_active_layer_state = LabelingApp._persist_active_layer_state
                _fit_class_selector_to_items = LabelingApp._fit_class_selector_to_items

                def _confirm_schema_reload(self):
                    return True

                def _schema_is_locked(self):
                    return False

                def _is_keypoints_layer(self):
                    return True

                def _is_segmentation_layer(self):
                    return False

                def _refresh_kp_index_lookup(self):
                    return None

                def load_image(self):
                    self.loaded = True

            class CacheStub:
                def clear(self):
                    return None

            class SessionStub:
                def __init__(self):
                    self.selected = []

                def select_class(self, class_id):
                    self.selected.append(class_id)

            app = SchemaDummy()
            app.classes = ["mouse"]
            app.kp_names = ["nose"]
            app.class_keypoints = {"mouse": ["nose"]}
            app.pose_classes = ["mouse"]
            app.pose_kp_names = ["nose"]
            app.pose_class_keypoints = {"mouse": ["nose"]}
            app.class_file = os.path.join(tmp, "classes.txt")
            app.keypoint_file = os.path.join(tmp, "keypoints.txt")
            app.class_keypoints_path = os.path.join(tmp, "class_keypoints.json")
            app.class_selector = SelectorStub(["mouse"])
            app.annotation_cache = CacheStub()
            app._active_class_id = 0
            app.layer_model_paths = {}
            app.predict_model_path = ""

            with patch("squeakpose.ui.main_window.QMessageBox.warning"):
                changed = LabelingApp._apply_class_manager_results(
                    app,
                    ["rat", "mouse"],
                    ["nose", "tail"],
                    {"mouse": ["nose"], "rat": ["nose", "tail"]},
                )

            self.assertTrue(changed)
            self.assertEqual(app.pose_classes, ["rat", "mouse"])
            self.assertEqual(app.pose_kp_names, ["nose", "tail"])
            self.assertEqual(app.pose_class_keypoints, {"rat": ["nose", "tail"], "mouse": ["nose"]})
            self.assertEqual(app.class_selector.currentIndex(), 1)
            self.assertEqual(app._active_class_id, 1)
            self.assertTrue(app.loaded)

            # With a project session bound, the selection is pushed into it too.
            session = SessionStub()
            app._project_session = session
            app.loaded = False
            with (
                patch.object(SchemaDummy, "_persist_active_layer_state", lambda self_app: None),
                patch("squeakpose.ui.main_window.QMessageBox.warning"),
            ):
                changed = LabelingApp._apply_class_manager_results(
                    app,
                    ["rat", "mouse", "object"],
                    ["nose", "tail"],
                    {"mouse": ["nose"], "rat": ["nose", "tail"], "object": ["nose"]},
                )

            self.assertTrue(changed)
            self.assertEqual(session.selected, [1])
            self.assertEqual(app._active_class_id, 1)

    def test_refresh_image_list_relocates_displayed_image_by_name(self):
        class QueueDummy:
            def __init__(self):
                self.images_queue = []
                self.loaded = 0
                self.progress_updates = 0

            def _refresh_queue_images(self):
                self.images_queue = self.rescanned[:]

            def _update_progress_label(self):
                self.progress_updates += 1

            def load_image(self):
                self.loaded += 1

        app = QueueDummy()
        app.images = ["vid_f000100.png", "vid_f000200.png"]
        app.current_idx = 1
        app._queue_current_idx = 1
        app.current_image_path = "/project/images_to_label/vid_f000200.png"
        # A newly exported frame sorts before the displayed one.
        app.rescanned = ["vid_f000050.png", "vid_f000100.png", "vid_f000200.png"]

        LabelingApp.refresh_image_list(app)

        self.assertEqual(app.images[app.current_idx], "vid_f000200.png")
        self.assertEqual(app._queue_current_idx, 2)
        self.assertEqual(app.loaded, 0)
        self.assertEqual(app.progress_updates, 1)

        # Displayed image vanished from the queue: clamp and reload.
        app.rescanned = ["vid_f000050.png"]
        LabelingApp.refresh_image_list(app)

        self.assertEqual(app.current_idx, 0)
        self.assertEqual(app._queue_current_idx, 0)
        self.assertEqual(app.loaded, 1)

    def test_inference_busy_release_derives_predict_busy_from_coordinator(self):
        from types import SimpleNamespace

        window = SimpleNamespace(
            _predict_busy=False,
            _prediction_coordinator=SimpleNamespace(is_busy=False),
        )

        LabelingApp._inference_controller_busy_changed(window, True)
        self.assertTrue(window._predict_busy)

        # A single-image prediction started while video inference was running.
        window._prediction_coordinator.is_busy = True
        LabelingApp._inference_controller_busy_changed(window, False)
        self.assertTrue(window._predict_busy)

        window._prediction_coordinator.is_busy = False
        LabelingApp._inference_controller_busy_changed(window, False)
        self.assertFalse(window._predict_busy)

    def test_video_export_dedupe_is_scoped_to_source_id(self):
        with TemporaryDirectory() as tmp:
            for name in (
                "session_sourcea_f000003.png",
                "session_sourceb_f000007.png",
            ):
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.write(b"frame")

            class ReviewDummy:
                base = "session"
                video_source_id = "sourcea"

                def _labeler_image_dir(self):
                    return tmp

            indices = VideoReviewDialog._existing_export_indices(ReviewDummy())

            self.assertEqual(indices, {3})

    def test_progress_label_shows_queue_count(self):
        with TemporaryDirectory() as tmp:
            labels_dir = os.path.join(tmp, "labels_all")
            os.makedirs(labels_dir, exist_ok=True)
            for name in ("queue_labeled", "shared"):
                with open(os.path.join(labels_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
                    f.write("0 0.5 0.5 0.2 0.2\n")

            app = LabelingApp.__new__(LabelingApp)
            app.label_dir = labels_dir
            app.images_queue = ["queue_labeled.jpg", "queue_unlabeled.jpg", "shared.jpg"]
            app.progress_label = _FakeLabel()

            LabelingApp._update_progress_label(app)

            self.assertEqual(app.progress_label.text, "Queue: 2/3 labeled")

    def test_fit_class_selector_uses_longest_class_name(self):
        app = LabelingApp.__new__(LabelingApp)
        app.classes = ["mouse", "very_long_behavioral_state"]
        app.class_selector = _FakeCombo()

        LabelingApp._fit_class_selector_to_items(app)

        self.assertEqual(
            app.class_selector.minimum_contents_length, len("very_long_behavioral_state")
        )

    def test_distillation_sample_count_applies_stride_and_cap(self):
        self.assertEqual(_distillation_sample_count(0, 30), 0)
        self.assertEqual(_distillation_sample_count(1, 30), 1)
        self.assertEqual(_distillation_sample_count(61, 30), 3)
        self.assertEqual(_distillation_sample_count(1000, 30, 10), 10)
        self.assertEqual(_distillation_sample_count(100, 0), 100)

    def test_ensure_project_structure_creates_distillation_directories(self):
        with TemporaryDirectory() as tmp:
            paths = _ensure_project_structure(tmp)

            for key in (
                "videos",
                "distillation",
                "distillation_unlabeled_images",
                "distillation_runs",
            ):
                self.assertTrue(os.path.isdir(paths[key]), key)

            expected = _project_paths(tmp)
            self.assertEqual(paths["videos"], expected["videos"])
            self.assertEqual(paths["distillation_runs"], expected["distillation_runs"])

    def test_distillation_export_discovery_uses_project_runs(self):
        with TemporaryDirectory() as tmp:
            export_path = os.path.join(
                tmp,
                "runs",
                "distillation",
                "dinov3-pose",
                "exported_models",
                "exported_last.pt",
            )
            os.makedirs(os.path.dirname(export_path), exist_ok=True)
            with open(export_path, "wb") as fh:
                fh.write(b"weights")

            roots = _distillation_export_search_roots(tmp)
            exports = _discover_distillation_exports(roots)

            self.assertEqual(
                roots,
                [("Project runs", os.path.join(tmp, "runs", "distillation"))],
            )
            self.assertEqual(
                exports,
                [
                    ("Project runs: dinov3-pose", os.path.abspath(export_path)),
                ],
            )


if __name__ == "__main__":
    unittest.main()
