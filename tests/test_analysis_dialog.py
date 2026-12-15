import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from analysis_dialog import ANALYSIS_CANCEL_KILL_AFTER_MS, AnalysisDialog, FrameAnnotationView
from squeakpose.services.analysis import analysis_video_output_key


class FrameAnnotationViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["analysis-dialog-test"])

    def setUp(self):
        self.view = FrameAnnotationView()
        self.view.resize(600, 400)
        frame = QPixmap(1000, 500)
        frame.fill(QColor("#000000"))
        self.view.set_frame(frame, 1000, 500)

    def tearDown(self):
        self.view.close()

    def test_zoom_keeps_cursor_anchored_in_image_coordinates(self):
        anchor = QPointF(450, 200)
        before = self.view._widget_to_image(anchor)

        self.view.set_zoom(2.0, anchor)
        after = self.view._widget_to_image(anchor)

        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        self.assertAlmostEqual(after[0], before[0])
        self.assertAlmostEqual(after[1], before[1])

    def test_segmentation_polygon_is_painted_over_frame(self):
        self.view.set_segmentation_polygons(
            [[(400.0, 150.0), (600.0, 150.0), (600.0, 350.0), (400.0, 350.0)]]
        )

        image = self.view.grab().toImage()
        center = image.pixelColor(300, 200)

        self.assertGreater(center.green(), 20)
        self.assertGreater(center.blue(), 20)

    def test_pose_keypoint_is_painted_over_frame(self):
        self.view.set_pose_overlay(
            (450.0, 200.0, 550.0, 300.0),
            [{"name": "nose", "x": 500.0, "y": 250.0, "confidence": 0.9}],
        )

        image = self.view.grab().toImage()
        center = image.pixelColor(300, 200)

        self.assertGreater(center.red(), 150)

    def test_polygon_roi_clicks_finish_on_first_vertex(self):
        self.view.set_mode("roi")
        emitted = []
        self.view.roiDrawn.connect(emitted.append)

        for point in ((100, 100), (500, 100), (300, 300), (100, 100)):
            QTest.mouseClick(
                self.view,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                QPoint(*point),
            )

        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["type"], "polygon")
        self.assertEqual(len(emitted[0]["points"]), 3)
        self.assertEqual(self.view.polygon_vertex_count, 0)

    def test_polygon_roi_backspace_undoes_and_escape_cancels(self):
        self.view.set_mode("roi")
        QTest.mouseClick(self.view, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
        QTest.mouseClick(self.view, Qt.MouseButton.LeftButton, pos=QPoint(500, 100))
        self.assertEqual(self.view.polygon_vertex_count, 2)

        QTest.keyClick(self.view, Qt.Key.Key_Backspace)
        self.assertEqual(self.view.polygon_vertex_count, 1)
        QTest.keyClick(self.view, Qt.Key.Key_Escape)
        self.assertEqual(self.view.polygon_vertex_count, 0)


class AnalysisDialogInputTests(unittest.TestCase):
    def test_class_switch_uses_legacy_pose_columns_and_matching_detection(self):
        import csv
        from tempfile import TemporaryDirectory

        from squeakpose.services.analysis import ProjectAnalysisBundle

        default = ["nose", "head", "left_ear", "right_ear", "back", "tail_base"]
        custom = ["nose", "head/upper body", "tail base", "tail tip"]
        canonical = default + custom[1:]
        with TemporaryDirectory() as tmp:
            pose = Path(tmp, "run.csv")
            keys = default + ["head_upper_body", "tail_base", "tail_tip"]
            with pose.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["frame_index", "class_name", "confidence"]
                    + [f"kp_{key}_{axis}" for key in keys for axis in ("x", "y")]
                )
                for cls, confidence, offset in [("mouse", 0.99, 100), ("mouse 2", 0.7, 200)]:
                    # The old writer copied the later tail-base slot to both columns.
                    slots = [0, 1, 2, 3, 4, 7, 6, 7, 8]
                    writer.writerow(
                        [0, cls, confidence] + [offset + slot for slot in slots for _ in ("x", "y")]
                    )
            bundle = ProjectAnalysisBundle("session.mp4", str(Path(tmp, "session.mp4")), str(pose))
            with patch("analysis_dialog.project_analysis_bundles", return_value=(bundle,)):
                dialog = AnalysisDialog(
                    None,
                    project_root=tmp,
                    app_base_dir=tmp,
                    layer_id="keypoints",
                    pose_keypoints=canonical,
                    class_keypoints={"mouse": default, "mouse 2": custom},
                )
            self.addCleanup(dialog.close)
            combo = dialog.analysis_class_combo
            combo.setCurrentIndex(combo.findData("mouse 2"))
            points = dialog.frame_view._pose_keypoints
            self.assertEqual([p["name"] for p in points], custom)
            self.assertEqual([p["x"] for p in points], [200, 206, 207, 208])
            combo.setCurrentIndex(combo.findData("mouse"))
            self.assertEqual([p["name"] for p in dialog.frame_view._pose_keypoints], default[:-1])

    def test_class_selection_belongs_to_analysis(self):
        from tempfile import TemporaryDirectory

        from tests.test_mixed_class_inference import mixed_rows

        with TemporaryDirectory() as tmp:
            path = Path(tmp, "input.csv")
            mixed_rows().drop(columns="subject_class").to_csv(path, index=False)
            dialog = AnalysisDialog(
                None, project_root=tmp, app_base_dir=tmp, layer_id="segmentation"
            )
            dialog.analysis_inputs["segmentation"] = str(path)
            dialog.csv_edit.setText(str(path))
            dialog._refresh_analysis_classes()
            self.assertEqual(dialog.analysis_class_combo.count(), 3)
            self.assertEqual(dialog.analysis_class_combo.currentData(), "*")
            dialog.analysis_class_combo.setCurrentIndex(
                dialog.analysis_class_combo.findData("mouse")
            )
            dialog._set_scale_points([(0, 0), (10, 0)])
            dialog.output_edit.setText(str(Path(tmp, "analysis")))
            self.assertEqual(dialog._config_payload()["subject_class"], "mouse")
            dialog.close()

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["analysis-input-test"])

    def test_combined_result_summary_shows_prediction_qc(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            dialog = AnalysisDialog(None, project_root=tmp, app_base_dir=tmp, layer_id="keypoints")
            dialog._show_result_summary(
                {
                    "summary": {
                        "analysis_kind": "pose_and_segmentation",
                        "frames": 10,
                        "pose_valid_frames": 10,
                        "segmentation_valid_frames": 10,
                        "prediction_qc_status_counts": {
                            "good": 8,
                            "warning": 2,
                            "bad": 0,
                        },
                        "prediction_qc_reason_counts": {
                            "extra_pose_detection": 2,
                        },
                    }
                }
            )

            text = dialog.summary_view.toPlainText()
            self.assertIn("Prediction QC: good=8, warning=2, bad=0", text)
            self.assertIn("extra_pose_detection=2", text)
            dialog.close()

    def test_reject_shuts_down_running_analysis_controller(self):
        from tempfile import TemporaryDirectory

        class _FakeController:
            def __init__(self):
                self.shutdown_calls = 0

            def shutdown(self):
                self.shutdown_calls += 1

        with TemporaryDirectory() as tmp:
            dialog = AnalysisDialog(None, project_root=tmp, app_base_dir=tmp, layer_id="keypoints")
            controller = _FakeController()
            dialog.analysis_controller = controller
            dialog.analysis_config_path = os.path.join(tmp, "analysis_config.json")

            with patch.object(dialog, "_save_analysis_setup") as save_setup:
                dialog.reject()

            save_setup.assert_called_once()
            self.assertEqual(controller.shutdown_calls, 1)
            self.assertIsNone(dialog.analysis_controller)
            self.assertIsNone(dialog.analysis_config_path)
            self.assertFalse(dialog.isVisible())

    def test_cancel_button_is_graceful_first_and_force_stop_second(self):
        from tempfile import TemporaryDirectory

        from squeakpose.workers.process import WorkerJobResult

        class _FakeController:
            is_running = True

            def __init__(self):
                self.cancel_calls = []
                self.force_stop_calls = 0

            def cancel(self, *, kill_after_ms=5000):
                self.cancel_calls.append(kill_after_ms)
                return True

            def force_stop(self):
                self.force_stop_calls += 1
                return True

            def shutdown(self):
                return True

            def deleteLater(self):
                return None

        with TemporaryDirectory() as tmp:
            dialog = AnalysisDialog(None, project_root=tmp, app_base_dir=tmp, layer_id="keypoints")
            self.assertFalse(dialog.cancel_analysis_btn.isEnabled())
            controller = _FakeController()
            dialog.analysis_controller = controller
            dialog._set_running(True)
            self.assertTrue(dialog.cancel_analysis_btn.isEnabled())

            dialog._cancel_analysis()

            self.assertEqual(controller.cancel_calls, [ANALYSIS_CANCEL_KILL_AFTER_MS])
            self.assertEqual(dialog.status_label.text(), "Canceling")
            self.assertEqual(dialog.cancel_analysis_btn.text(), "Force Stop")

            dialog._cancel_analysis()
            self.assertEqual(controller.force_stop_calls, 1)

            # A force stop produces no canceled result; the terminal still lands as Canceled.
            dialog._analysis_job_finished(WorkerJobResult(state="cancelled", exit_code=-1))
            self.assertEqual(dialog.status_label.text(), "Canceled")
            self.assertFalse(dialog.cancel_analysis_btn.isEnabled())
            self.assertEqual(dialog.cancel_analysis_btn.text(), "Cancel Analysis")
            dialog.analysis_controller = None
            dialog.close()

    def test_canceled_result_is_not_recorded_as_completed_analysis(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            dialog = AnalysisDialog(None, project_root=tmp, app_base_dir=tmp, layer_id="keypoints")
            dialog.status_label.setText("Canceling")

            record_patch = patch("analysis_dialog.record_project_video_analysis_output")
            summary_patch = patch.object(dialog, "_show_result_summary")
            with record_patch as record_output, summary_patch as show_summary:
                dialog._handle_worker_event(
                    {
                        "event": "result",
                        "canceled": True,
                        "had_error": False,
                        "output_dir": os.path.join(tmp, "analysis"),
                    }
                )

            self.assertEqual(dialog.status_label.text(), "Canceled")
            self.assertIn("Previous results were left unchanged", dialog.log_view.toPlainText())
            record_output.assert_not_called()
            show_summary.assert_not_called()
            dialog.close()

    def test_start_analysis_reports_invalid_output_directory(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            invalid_parent = Path(tmp) / "not-a-directory"
            invalid_parent.write_text("occupied", encoding="utf-8")
            output_dir = invalid_parent / "analysis"
            dialog = AnalysisDialog(
                None,
                project_root=tmp,
                app_base_dir=tmp,
                layer_id="keypoints",
            )
            dialog._validated_analysis_config = SimpleNamespace(
                as_dict=lambda: {"output_dir": str(output_dir)}
            )

            with (
                patch.object(dialog, "_validate_inputs", return_value=True),
                patch("analysis_dialog.create_worker_config") as create_config,
                patch("analysis_dialog.QMessageBox.warning") as warning,
            ):
                dialog._start_analysis()

            create_config.assert_not_called()
            warning.assert_called_once()
            self.assertEqual(warning.call_args.args[1], "Analysis failed")
            self.assertIn("analysis output directory", warning.call_args.args[2])
            self.assertIsNone(dialog.analysis_controller)
            dialog.close()

    def test_project_video_selector_sets_both_video_and_inference_csv(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "videos" / "session.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            csv_path = root / "inference outputs" / "segmentation" / "run_segmentation.csv"
            csv_path.parent.mkdir(parents=True)
            csv_path.write_text("frame,det,mask_polygon\n", encoding="utf-8")
            runs = root / "inference outputs" / "runs"
            runs.mkdir()
            (runs / "run.json").write_text(
                json.dumps(
                    {
                        "video_path": str(video),
                        "created_at": "2026-08-20T12:00:00",
                        "passes": [
                            {
                                "layer_id": "segmentation",
                                "csv_path": str(csv_path),
                                "had_error": False,
                                "canceled": False,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            dialog = AnalysisDialog(
                None, project_root=tmp, app_base_dir=tmp, layer_id="segmentation"
            )

            self.assertEqual(dialog.project_video_combo.count(), 2)
            self.assertEqual(dialog.video_edit.text(), str(video))
            self.assertEqual(dialog.csv_edit.text(), str(csv_path))
            self.assertIn("run_segmentation.csv", dialog.input_detail_label.text())
            self.assertEqual(dialog.analysis_coverage_label.text(), "0 of 1 analyzed")
            self.assertEqual(
                dialog.analysis_status_badges["segmentation"].property("state"), "missing"
            )
            dialog.close()

    def test_project_video_selector_shows_completed_analysis(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "videos" / "session.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            inference_csv = root / "inference outputs" / "keypoints" / "run_pose.csv"
            inference_csv.parent.mkdir(parents=True)
            inference_csv.write_text("frame,det,kp_nose_x,kp_nose_y\n", encoding="utf-8")
            runs = root / "inference outputs" / "runs"
            runs.mkdir()
            (runs / "run.json").write_text(
                json.dumps(
                    {
                        "video_path": str(video),
                        "created_at": "2026-09-09T12:00:00",
                        "passes": [{"layer_id": "keypoints", "csv_path": str(inference_csv)}],
                    }
                ),
                encoding="utf-8",
            )
            output = root / "analysis outputs" / "session" / "keypoints"
            output.mkdir(parents=True)
            (output / "analysis_features.csv").write_text("frame\n0\n", encoding="utf-8")
            (output / "analysis_summary.json").write_text(
                json.dumps({"layer_id": "keypoints", "video_path": str(video)}),
                encoding="utf-8",
            )

            dialog = AnalysisDialog(None, project_root=tmp, app_base_dir=tmp)

            self.assertIn("Analysis: Pose", dialog.project_video_combo.itemText(1))
            self.assertEqual(dialog.analysis_coverage_label.text(), "1 of 1 analyzed")
            self.assertEqual(
                dialog.analysis_status_badges["keypoints"].property("state"), "complete"
            )
            self.assertEqual(
                dialog.analysis_status_badges["segmentation"].property("state"), "missing"
            )
            dialog.close()

    def test_project_video_with_both_layers_defaults_to_combined_analysis(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "videos" / "session.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            inference = root / "inference outputs"
            pose_csv = inference / "keypoints" / "run_pose.csv"
            segment_csv = inference / "segmentation" / "run_segmentation.csv"
            pose_csv.parent.mkdir(parents=True)
            segment_csv.parent.mkdir(parents=True)
            pose_csv.write_text(
                "frame,det,x1,y1,x2,y2,kp_nose_x,kp_nose_y,image_width,image_height\n"
                "0,0,50,51,80,81,60,60,1280,720\n",
                encoding="utf-8",
            )
            segment_csv.write_text(
                "frame,det,x1,y1,x2,y2,mask_polygon,image_width,image_height\n"
                '0,0,1,2,20,21,"[[1, 2], [20, 2], [20, 21]]",1280,720\n',
                encoding="utf-8",
            )
            runs = inference / "runs"
            runs.mkdir()
            (runs / "run.json").write_text(
                json.dumps(
                    {
                        "video_path": str(video),
                        "created_at": "2026-08-27T12:00:00",
                        "passes": [
                            {"layer_id": "keypoints", "csv_path": str(pose_csv)},
                            {"layer_id": "segmentation", "csv_path": str(segment_csv)},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            dialog = AnalysisDialog(None, project_root=tmp, app_base_dir=tmp, layer_id="keypoints")

            self.assertEqual(dialog.analysis_mode_combo.count(), 3)
            self.assertEqual(dialog.analysis_mode_combo.currentData(), "both")
            self.assertEqual(dialog.analysis_inputs["keypoints"], str(pose_csv))
            self.assertEqual(dialog.analysis_inputs["segmentation"], str(segment_csv))
            self.assertEqual(
                dialog.output_edit.text(),
                os.path.join(
                    tmp,
                    "analysis outputs",
                    analysis_video_output_key("session.mp4"),
                    "combined",
                ),
            )
            self.assertIn("Pose:", dialog.input_detail_label.text())
            self.assertIn("Segmentation:", dialog.input_detail_label.text())
            self.assertIn("1 keypoints", dialog.frame_info_label.text())
            self.assertEqual(dialog.frame_view._tracking_bbox, (1.0, 2.0, 20.0, 21.0))
            dialog.analysis_mode_combo.setCurrentIndex(
                dialog.analysis_mode_combo.findData("keypoints")
            )
            self.assertEqual(
                dialog.output_edit.text(),
                os.path.join(
                    tmp,
                    "analysis outputs",
                    analysis_video_output_key("session.mp4"),
                    "keypoints",
                ),
            )
            self.assertEqual(dialog.frame_view._tracking_bbox, (50.0, 51.0, 80.0, 81.0))
            dialog.close()

    def test_project_video_scale_rois_and_priority_restore_after_reopen(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "videos" / "session.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            csv_path = root / "inference outputs" / "segmentation" / "run_segmentation.csv"
            csv_path.parent.mkdir(parents=True)
            csv_path.write_text(
                "frame,det,mask_polygon,image_width,image_height\n0,-1,,1280,720\n",
                encoding="utf-8",
            )
            runs = root / "inference outputs" / "runs"
            runs.mkdir()
            (runs / "run.json").write_text(
                json.dumps(
                    {
                        "video_path": str(video),
                        "created_at": "2026-08-21T12:00:00",
                        "passes": [
                            {
                                "layer_id": "segmentation",
                                "csv_path": str(csv_path),
                                "had_error": False,
                                "canceled": False,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            shape = {
                "type": "polygon",
                "points": [[10, 10], [100, 10], [100, 100], [10, 100]],
            }

            first = AnalysisDialog(
                None, project_root=tmp, app_base_dir=tmp, layer_id="segmentation"
            )
            first._set_scale_points([(20, 20), (80, 20)])
            first.real_distance_spin.setValue(50)
            first.annotation_state.add_roi(shape, name="Open")
            first.annotation_state.add_roi(shape, name="Center")
            first._refresh_roi_list()
            first.roi_list.setCurrentRow(1)
            first._move_selected_roi(-1)
            first.close()

            reopened = AnalysisDialog(
                None, project_root=tmp, app_base_dir=tmp, layer_id="segmentation"
            )

            self.assertEqual(reopened.scale_points, [(20.0, 20.0), (80.0, 20.0)])
            self.assertEqual(reopened.real_distance_spin.value(), 50.0)
            self.assertEqual(
                [roi["name"] for roi in reopened.rois],
                ["Center", "Open"],
            )
            self.assertIn("Restored saved scale", reopened.setup_persistence_label.text())
            reopened.close()


if __name__ == "__main__":
    unittest.main()
