"""Saved inference discovery, source-frame lookup, and behavior-view overlays."""

import json
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from squeakpose.annotation.behavior import Behavior
from squeakpose.services.behavior_labels import save_behavior_catalog
from squeakpose.services.behavior_overlays import discover_overlay_sources, index_overlay_csv
from squeakpose.services.behavior_video import index_video
from squeakpose.ui.behavior_labeler import BehaviorLabelerDialog
from tests.test_behavior_labeler import make_video
from tests.test_inference_review_service import _pose_row, _segment_row, _write_output


class BehaviorOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["behavior-overlays-test"])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "video.mkv"
        make_video(self.video)
        self.dialog = None

    def tearDown(self):
        if self.dialog:
            self.dialog.draft = False
            self.dialog.reject()
            self.wait_jobs()
            self.dialog.deleteLater()
            self.app.processEvents()
        self.temp.cleanup()

    def output(self, layer, rows, **kwargs):
        return _write_output(
            self.root,
            self.video.name,
            layer,
            rows,
            recorded_video_path=str(self.video),
            **kwargs,
        )

    def wait_jobs(self):
        end = time.monotonic() + 5
        while self.dialog.overlay_jobs and time.monotonic() < end:
            QTest.qWait(10)
        self.assertFalse(self.dialog.overlay_jobs, "Overlay worker did not finish")

    def open_dialog(self):
        save_behavior_catalog(str(self.root), [Behavior("rearing", "Rearing", "#ffaa00")])
        self.dialog = BehaviorLabelerDialog(str(self.root))
        self.dialog._video_ready(index_video(str(self.video)))
        self.wait_jobs()
        return self.dialog

    def test_discovery_uses_latest_successful_layers_for_browsed_source(self):
        self.output("keypoints", [_pose_row(0)], run_id="old", created_at="2026-01-01")
        newest = self.output("keypoints", [_pose_row(0)], run_id="new", created_at="2026-02-01")
        segment = self.output("segmentation", [_segment_row(0)], run_id="seg")
        self.output("keypoints", [_pose_row(0)], run_id="failed", created_at="2026-03-01")
        manifest = self.root / "inference outputs/runs/failed.json"
        payload = json.loads(manifest.read_text())
        payload["passes"][0]["had_error"] = True
        manifest.write_text(json.dumps(payload))
        sources = discover_overlay_sources(str(self.root), str(self.video))
        self.assertEqual(sources["keypoints"].csv_path, str(newest))
        self.assertEqual(sources["segmentation"].csv_path, str(segment))

    def test_unrelated_same_name_video_does_not_match(self):
        self.output("keypoints", [_pose_row(0)])
        folder = self.root / "unrelated"
        folder.mkdir()
        other = folder / self.video.name
        other.write_bytes(self.video.read_bytes())
        self.assertIsNone(discover_overlay_sources(str(self.root), str(other))["keypoints"])
        self.video.unlink()
        self.assertIsNone(discover_overlay_sources(str(self.root), str(other))["keypoints"])

    def test_exact_frames_multiple_detections_empty_rows_and_multiline_csv(self):
        path = self.output(
            "keypoints",
            [
                _pose_row(0, model_path="model\nwith newline.pt"),
                _pose_row(0, detection_index=1, track_id=7, kp_nose_x=31),
                _pose_row(2, detection_index=-1),
                _pose_row(4, kp_nose_x=44),
            ],
        )
        index = index_overlay_csv(str(path), "keypoints", 8)
        self.assertEqual(len(index.overlays(0)), 2)
        self.assertEqual(index.overlays(0)[1].animal_id, "animal_7")
        self.assertEqual(index.overlays(1), ())
        self.assertEqual(index.overlays(2), ())
        self.assertEqual(index.overlays(7), ())
        points = dict((name, x) for name, x, _, _ in index.overlays(4)[0].keypoints)
        self.assertEqual(points["nose"], 44)
        self.assertEqual(len(index.overlays(0)), 2)  # Backward seek.

    def test_legacy_segmentation_frame_column_and_polygon(self):
        path = self.output("segmentation", [_segment_row(3)])
        index = index_overlay_csv(str(path), "segmentation", 8)
        self.assertEqual(index.frame_column, "frame")
        self.assertTrue(index.overlays(3)[0].mask_polygon)
        self.assertEqual(index.overlays(2), ())

    def test_invalid_frame_alignment_changed_file_and_cancel_are_rejected(self):
        path = self.output("keypoints", [_pose_row(8)])
        with self.assertRaisesRegex(ValueError, "fit this video"):
            index_overlay_csv(str(path), "keypoints", 8)
        path = self.output("keypoints", [_pose_row(2), _pose_row(1)])
        with self.assertRaisesRegex(ValueError, "ordered"):
            index_overlay_csv(str(path), "keypoints", 8)
        with self.assertRaises(InterruptedError):
            index_overlay_csv(str(path), "keypoints", 8, canceled=lambda: True)
        path = self.output("keypoints", [_pose_row(0)])
        index = index_overlay_csv(str(path), "keypoints", 8)
        with path.open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            index.overlays(0)

    def test_both_layers_render_toggle_and_clear_on_missing_frame(self):
        self.output("keypoints", [_pose_row(0), _pose_row(3)])
        self.output("segmentation", [_segment_row(0), _segment_row(3)])
        dialog = self.open_dialog()
        self.assertEqual(set(dialog.overlay_indices), {"keypoints", "segmentation"})
        self.assertTrue(all(check.isEnabled() for check in dialog.overlay_checks.values()))
        self.assertGreater(len(dialog.overlay_items), 3)
        dialog.overlay_checks["keypoints"].setChecked(False)
        self.assertFalse(
            any(getattr(item, "text", lambda: "")() == "nose" for item in dialog.overlay_items)
        )
        dialog.overlay_checks["segmentation"].setChecked(False)
        self.assertFalse(dialog.overlay_items)
        dialog.overlay_checks["keypoints"].setChecked(True)
        self.assertTrue(dialog.overlay_items)
        dialog.seek(1)
        self.assertFalse(dialog.overlay_items)
        dialog.seek(3)
        self.assertTrue(dialog.overlay_items)
        dialog.seek(0)
        self.assertTrue(dialog.overlay_items)
        self.assertFalse(dialog.document.intervals)

    def test_missing_layers_warn_to_run_inference_but_allow_labeling(self):
        dialog = self.open_dialog()
        self.assertIn("Missing Keypoints and Segmentation", dialog.overlay_status.text())
        self.assertIn("Run Inference", dialog.overlay_status.text())
        self.assertFalse(any(check.isEnabled() for check in dialog.overlay_checks.values()))
        dialog._mark_start()
        dialog.seek(1)
        dialog._mark_end()
        dialog._apply_interval()
        self.assertEqual(len(dialog.document.intervals), 1)

    def test_partial_results_and_stale_video_callbacks(self):
        self.output("keypoints", [_pose_row(0)])
        dialog = self.open_dialog()
        self.assertIn("Missing Segmentation", dialog.overlay_status.text())
        old_index = dialog.overlay_indices["keypoints"]
        old_generation = dialog.overlay_generation
        dialog._reset_overlays()
        dialog._overlay_loaded(old_generation, "keypoints", old_index)
        dialog._draw_overlays()
        self.assertFalse(dialog.overlay_indices)
        self.assertFalse(dialog.overlay_items)

    def test_close_cancels_loading_without_blocking_or_destroying_worker(self):
        self.output("keypoints", [_pose_row(0)])

        def slow_index(*args, canceled, **kwargs):
            while not canceled():
                time.sleep(0.005)
            raise InterruptedError()

        with patch("squeakpose.ui.behavior_labeler.index_overlay_csv", slow_index):
            save_behavior_catalog(str(self.root), [Behavior("rearing", "Rearing", "#ffaa00")])
            self.dialog = BehaviorLabelerDialog(str(self.root))
            self.dialog._video_ready(index_video(str(self.video)))
            self.assertTrue(self.dialog.overlay_jobs)
            self.dialog.reject()
            self.wait_jobs()
            self.assertIsNone(self.dialog.reader)
