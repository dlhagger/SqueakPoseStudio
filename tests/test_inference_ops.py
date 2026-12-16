import csv
import os
import signal
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import inference_ops
import inference_worker
from inference_ops import (
    probe_video_metadata,
    run_depth_video_inference,
    run_pose_video_inference,
    run_segmentation_video_inference,
    segmentation_rows_from_result,
)
from inference_worker import run_inference_worker
from squeakpose.services import inference_runtime


class _Tensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def numpy(self):
        return self

    def tolist(self):
        return self._data

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]


class _Boxes:
    def __init__(self, xyxy=None, xywh=None, conf=None, cls=None, ids=None):
        self.xyxy = _Tensor(xyxy or [])
        self.xywh = _Tensor(xywh or [])
        self.conf = _Tensor(conf or []) if conf is not None else None
        self.cls = _Tensor(cls or []) if cls is not None else None
        self.id = _Tensor(ids) if ids is not None else None
        self._n = len(xyxy or [])

    def __len__(self):
        return self._n


class _Keypoints:
    def __init__(self, data, xyn=None):
        self.data = _Tensor(data)
        self.xyn = _Tensor(xyn or [])


class _Masks:
    def __init__(self, xy=None, data=None):
        self.xy = xy or []
        self.data = _Tensor(data or [])


class _Result:
    def __init__(self, *, boxes, keypoints=None, masks=None, orig_shape=(20, 40), names=None):
        self.boxes = boxes
        self.keypoints = keypoints
        self.masks = masks
        self.orig_shape = orig_shape
        self.names = names or {0: "mouse"}
        self.speed = {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0}


class _FakeCapture:
    def __init__(self, frames, *, opened=True, fps=5.0):
        self._frames = list(frames)
        self._opened = opened
        self._fps = fps
        self.released = False

    def isOpened(self):
        return self._opened

    def get(self, prop):
        if prop == _FakeCv2.CAP_PROP_FRAME_COUNT:
            return len(self._frames)
        if prop == _FakeCv2.CAP_PROP_FPS:
            return self._fps
        return 0

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self):
        self.released = True


class _FakeCv2:
    CAP_PROP_FRAME_COUNT = 7
    CAP_PROP_FPS = 5

    def __init__(self, frames, *, opened=True, fps=5.0):
        self.frames = frames
        self.opened = opened
        self.fps = fps
        self.captures = []
        self.writers = []

    def VideoCapture(self, _path):
        cap = _FakeCapture(self.frames, opened=self.opened, fps=self.fps)
        self.captures.append(cap)
        return cap

    @staticmethod
    def VideoWriter_fourcc(*_args):
        return 1234

    def VideoWriter(self, path, _fourcc, fps, size):
        writer = _FakeWriter(path, fps, size)
        self.writers.append(writer)
        return writer

    @staticmethod
    def resize(array, size):
        width, height = size
        return np.resize(array, (height, width, array.shape[2]))


class _FakeWriter:
    def __init__(self, path, fps, size):
        self.path = path
        self.fps = fps
        self.size = size
        self.frames = []
        self.released = False

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(np.asarray(frame).copy())

    def release(self):
        self.released = True


class _PoseModel:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        count = len(kwargs["source"])
        out = self.results[:count]
        self.results = self.results[count:]
        return out

    def track(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.results)


class _SegModel:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def predict(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return iter(self.results)

    def track(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return iter(self.results)


class _DepthResult:
    def __init__(self, data):
        self.depth = type("Depth", (), {"data": np.asarray(data, dtype=np.float32)})()


class _DepthModel:
    task = "depth"

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [self.results.pop(0)]


class InferenceOpsTests(unittest.TestCase):
    def test_pose_worker_exports_only_each_class_landmarks_at_their_model_indices(self):
        names = ["nose", "tail_base", "head/upper body", "tail base", "tail_base__2"]
        schema = {"mouse": names[:2], "mouse 2": [names[0], *names[2:]]}
        result = _Result(
            boxes=_Boxes(xyxy=[[0, 0, 10, 10]] * 2, cls=[0, 1]),
            keypoints=_Keypoints([[[i, i, 0.8] for i in range(5)]] * 2),
            names={0: "mouse", 1: "mouse 2"},
        )
        with TemporaryDirectory() as tmp:
            output = str(Path(tmp, "pose.csv"))
            status = run_inference_worker(
                {
                    "mode": "pose",
                    "model_path": "model.pt",
                    "video_path": "source.mp4",
                    "csv_path": output,
                    "classes": list(schema),
                    "kp_names": names,
                    "class_keypoints": schema,
                },
                model_factory=lambda _: _PoseModel([result]),
                cv2_module=_FakeCv2(["frame"]),
                event_writer=lambda _: None,
            )
            self.assertEqual(status, 0)
            with open(output, newline="") as handle:
                reader = csv.DictReader(handle)
                mouse, mouse2 = list(reader)
                self.assertEqual(len(reader.fieldnames), len(set(reader.fieldnames)))
            self.assertEqual(mouse["kp_tail_base_x"], "1")
            self.assertEqual(mouse["kp_tail_base__2_x"], "")
            self.assertEqual(mouse2["kp_tail_base_x"], "")
            self.assertEqual(mouse2["kp_tail_base__2_x"], "3")
            self.assertEqual(mouse2["kp_tail_base__2__2_x"], "4")

    def test_pose_worker_rejects_mismatched_landmarks_before_publishing_rows(self):
        for count, declared, empty in (
            (2, False, False),
            (6, False, False),
            (2, True, False),
            (6, False, True),
        ):
            with (
                self.subTest(count=count, declared=declared, empty=empty),
                TemporaryDirectory() as tmp,
            ):
                if empty:
                    result = _Result(
                        boxes=_Boxes(), keypoints=SimpleNamespace(data=np.empty((0, count, 3)))
                    )
                else:
                    result = _Result(
                        boxes=_Boxes(xyxy=[[0, 0, 10, 10]], cls=[0]),
                        keypoints=_Keypoints([[[1, 2, 0.9]] * count]),
                    )
                model = _PoseModel([result])
                if declared:
                    model.model = SimpleNamespace(kpt_shape=[count, 3])
                output = Path(tmp, "pose.csv")
                events = []
                code = run_inference_worker(
                    {
                        "mode": "pose",
                        "model_path": "model.pt",
                        "video_path": "video.mp4",
                        "csv_path": str(output),
                        "classes": ["mouse"],
                        "kp_names": ["nose", "head", "back", "tail"],
                    },
                    model_factory=lambda _: model,
                    cv2_module=_FakeCv2(["frame"]),
                    event_writer=events.append,
                )
                self.assertEqual(code, 1)
                self.assertIn(f"outputs {count} keypoints", events[-1]["error_message"])
                self.assertEqual(events[-1]["rows_written"], 0)
                if declared:
                    self.assertFalse(output.exists())
                    self.assertFalse(model.calls)

    def test_root_compatibility_exports_preserve_identity(self):
        public_names = (
            "DEPTH_FIELDNAMES",
            "POSE_BASE_FIELDNAMES",
            "SEGMENTATION_FIELDNAMES",
            "CancelCallback",
            "InferenceRunResult",
            "ProgressCallback",
            "VideoMetadata",
            "keypoint_column_key",
            "pose_inference_fieldnames",
            "pose_inference_rows_from_result",
            "probe_video_metadata",
            "run_depth_video_inference",
            "run_pose_video_inference",
            "run_segmentation_video_inference",
            "segmentation_rows_from_result",
        )

        for name in public_names:
            with self.subTest(name=name):
                self.assertIs(
                    getattr(inference_ops, name),
                    getattr(inference_runtime, name),
                )

    def test_probe_video_metadata_reads_count_and_fps(self):
        cv2 = _FakeCv2(["f1", "f2"], fps=12.5)

        meta = probe_video_metadata("video.mp4", cv2)

        self.assertTrue(meta.opened)
        self.assertEqual(meta.total_frames, 2)
        self.assertEqual(meta.fps, 12.5)
        self.assertTrue(cv2.captures[0].released)

    def test_segmentation_rows_include_explicit_no_detection_row(self):
        rows = segmentation_rows_from_result(
            _Result(boxes=_Boxes()),
            3,
            classes=["mouse"],
            include_binary_mask=False,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["frame"], 3)
        self.assertEqual(rows[0]["det"], -1)
        self.assertEqual(rows[0]["class_id"], "")
        self.assertIsNone(rows[0]["binary_mask"])

    def test_run_pose_video_inference_streams_csv_rows(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "pose.csv")
            cv2 = _FakeCv2(["frame0", "frame1"], fps=10.0)
            model = _PoseModel(
                [
                    _Result(boxes=_Boxes(), orig_shape=(20, 40)),
                    _Result(
                        boxes=_Boxes(
                            xyxy=[[1, 2, 11, 12]],
                            xywh=[[6, 7, 10, 10]],
                            conf=[0.9],
                            cls=[0],
                        ),
                        keypoints=_Keypoints([[[3, 4, 0.8]]], [[[0.075, 0.2]]]),
                        orig_shape=(20, 40),
                    ),
                ]
            )
            progress = []

            result = run_pose_video_inference(
                model=model,
                cv2_module=cv2,
                video_path="video.mp4",
                csv_path=csv_path,
                model_path="model.pt",
                classes=["mouse"],
                kp_names=["nose"],
                device="cpu",
                batch_size=1,
                total_frames=2,
                fps=10.0,
                progress_callback=lambda processed, total, message: progress.append(
                    (processed, total, message)
                ),
            )

            self.assertFalse(result.had_error)
            self.assertEqual(result.rows_written, 2)
            self.assertEqual(result.processed_frames, 2)
            self.assertEqual(len(model.calls), 2)
            self.assertEqual(model.calls[0]["batch"], 1)
            self.assertFalse(model.calls[0]["end2end"])
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["detection_index"], "-1")
            self.assertEqual(rows[1]["class_name"], "mouse")
            self.assertEqual(rows[1]["kp_nose_x"], "3")
            self.assertEqual(progress[-1], (2, 2, "Inferencing frame 2/2"))

    def test_run_pose_video_inference_rejects_short_result_batch(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "pose.csv")
            cv2 = _FakeCv2(["frame0", "frame1"])
            model = _PoseModel([_Result(boxes=_Boxes())])

            result = run_pose_video_inference(
                model=model,
                cv2_module=cv2,
                video_path="video.mp4",
                csv_path=csv_path,
                model_path="model.pt",
                classes=["mouse"],
                kp_names=["nose"],
                device="cpu",
                batch_size=2,
                total_frames=2,
                fps=10.0,
            )

            self.assertTrue(result.had_error)
            self.assertEqual(result.processed_frames, 0)
            self.assertIn("1 results for 2 input frames", result.error_message)

    def test_run_pose_tracking_streams_ids_and_qc_metadata(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "pose_tracked.csv")
            model = _PoseModel(
                [
                    _Result(
                        boxes=_Boxes(
                            xyxy=[[1, 2, 11, 12], [20, 2, 30, 12]],
                            xywh=[[6, 7, 10, 10], [25, 7, 10, 10]],
                            conf=[0.9, 0.8],
                            cls=[0, 0],
                            ids=[4, 9],
                        ),
                        orig_shape=(20, 40),
                    ),
                    _Result(boxes=_Boxes(), orig_shape=(20, 40)),
                ]
            )

            result = run_pose_video_inference(
                model=model,
                cv2_module=None,
                video_path="video.mp4",
                csv_path=csv_path,
                model_path="pose.pt",
                classes=["mouse"],
                kp_names=[],
                device="cpu",
                batch_size=8,
                total_frames=2,
                fps=10.0,
                tracking_enabled=True,
                expected_animal_count=2,
                tracker_type="botsort",
                tracker_profile="fixed_camera_v1",
            )

            self.assertFalse(result.had_error)
            self.assertEqual(result.unique_track_ids, (4, 9))
            self.assertEqual(result.frames_with_track_count_mismatch, 1)
            self.assertEqual(result.frames_without_track_ids, 1)
            self.assertEqual(model.calls[0]["source"], "video.mp4")
            self.assertTrue(model.calls[0]["stream"])
            self.assertTrue(model.calls[0]["persist"])
            self.assertIn("fixed_camera_botsort.yaml", model.calls[0]["tracker"])
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["track_id"], "4")
            self.assertEqual(rows[0]["tracks_in_frame"], "2")
            self.assertEqual(rows[0]["expected_animal_count"], "2")
            self.assertEqual(rows[0]["tracker_type"], "botsort")
            self.assertEqual(rows[-1]["detection_index"], "-1")
            self.assertEqual(rows[-1]["tracks_in_frame"], "0")

    def test_pose_inference_cancellation_preserves_completed_rows(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "pose.csv")
            cv2 = _FakeCv2(["frame0", "frame1"])
            model = _PoseModel(
                [
                    _Result(boxes=_Boxes()),
                    _Result(boxes=_Boxes()),
                ]
            )
            cancel_checks = iter([False, False, False, True])

            result = run_pose_video_inference(
                model=model,
                cv2_module=cv2,
                video_path="video.mp4",
                csv_path=csv_path,
                model_path="model.pt",
                classes=["mouse"],
                kp_names=["nose"],
                device="cpu",
                batch_size=2,
                total_frames=2,
                fps=10.0,
                cancel_requested=lambda: next(cancel_checks, True),
            )

            self.assertTrue(result.canceled)
            self.assertFalse(result.had_error)
            self.assertEqual(result.processed_frames, 1)
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 1)

    def test_run_segmentation_video_inference_writes_json_polygons_without_binary_masks(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "seg.csv")
            model = _SegModel(
                [
                    _Result(
                        boxes=_Boxes(
                            xyxy=[[1, 2, 11, 12]],
                            conf=[0.95],
                            cls=[0],
                        ),
                        masks=_Masks(xy=[[[1, 2], [11, 2], [11, 12]]], data=[[[1, 0], [0, 1]]]),
                    )
                ]
            )

            result = run_segmentation_video_inference(
                model=model,
                video_path="video.mp4",
                csv_path=csv_path,
                classes=["mouse"],
                device="cpu",
                total_frames=1,
                model_path="segment.pt",
                fps=10.0,
            )

            self.assertFalse(result.had_error)
            self.assertEqual(result.rows_written, 1)
            self.assertFalse(model.calls[0][1]["end2end"])
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["class_name"], "mouse")
            self.assertEqual(rows[0]["video_path"], "video.mp4")
            self.assertEqual(rows[0]["model_path"], "segment.pt")
            self.assertEqual(rows[0]["frame_index"], "0")
            self.assertEqual(rows[0]["time_seconds"], "0.0")
            self.assertEqual(rows[0]["image_width"], "40")
            self.assertEqual(rows[0]["image_height"], "20")
            self.assertEqual(rows[0]["binary_mask"], "")
            self.assertEqual(rows[0]["mask_polygon"], "[[1, 2], [11, 2], [11, 12]]")

    def test_run_depth_video_inference_writes_summary_and_preview(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "depth.csv")
            preview_path = os.path.join(tmp, "depth_preview.mp4")
            cv2 = _FakeCv2([np.zeros((2, 3, 3), dtype=np.uint8)], fps=10.0)
            model = _DepthModel([_DepthResult([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])])

            result = run_depth_video_inference(
                model=model,
                cv2_module=cv2,
                numpy_module=np,
                video_path="video.mp4",
                csv_path=csv_path,
                preview_path=preview_path,
                model_path="yolo26n-depth.pt",
                device="cpu",
                total_frames=1,
                fps=10.0,
            )

            self.assertFalse(result.had_error)
            self.assertEqual(result.rows_written, 1)
            self.assertEqual(result.preview_path, preview_path)
            self.assertEqual(len(cv2.writers[0].frames), 1)
            self.assertTrue(cv2.writers[0].released)
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["frame_index"], "0")
            self.assertEqual(rows[0]["median_depth"], "2.5")
            self.assertEqual(rows[0]["scale_status"], "model_default")

    def test_run_segmentation_tracking_serializes_track_columns(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "seg_tracked.csv")
            model = _SegModel(
                [
                    _Result(
                        boxes=_Boxes(
                            xyxy=[[1, 2, 11, 12]],
                            conf=[0.95],
                            cls=[0],
                            ids=[7],
                        ),
                        masks=_Masks(xy=[[[1, 2], [11, 2], [11, 12]]]),
                    )
                ]
            )

            result = run_segmentation_video_inference(
                model=model,
                video_path="video.mp4",
                csv_path=csv_path,
                classes=["mouse"],
                device="cpu",
                total_frames=1,
                model_path="segment.pt",
                fps=10.0,
                tracking_enabled=True,
                expected_animal_count=1,
                tracker_type="bytetrack",
                tracker_profile="fixed_camera_v1",
            )

            self.assertFalse(result.had_error)
            self.assertEqual(result.unique_track_ids, (7,))
            self.assertEqual(result.frames_with_track_count_mismatch, 0)
            self.assertEqual(model.calls[0][1]["source"], "video.mp4")
            self.assertTrue(model.calls[0][1]["persist"])
            self.assertIn("fixed_camera_bytetrack.yaml", model.calls[0][1]["tracker"])
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                row = next(csv.DictReader(fh))
            self.assertEqual(row["track_id"], "7")
            self.assertEqual(row["tracks_in_frame"], "1")
            self.assertEqual(row["expected_animal_count"], "1")
            self.assertEqual(row["tracker_type"], "bytetrack")

    def test_segmentation_inference_cancellation_preserves_completed_rows(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "seg.csv")
            model = _SegModel(
                [
                    _Result(boxes=_Boxes()),
                    _Result(boxes=_Boxes()),
                ]
            )
            cancel_checks = iter([False, True])

            result = run_segmentation_video_inference(
                model=model,
                video_path="video.mp4",
                csv_path=csv_path,
                classes=["mouse"],
                device="cpu",
                total_frames=2,
                cancel_requested=lambda: next(cancel_checks, True),
            )

            self.assertTrue(result.canceled)
            self.assertFalse(result.had_error)
            self.assertEqual(result.processed_frames, 1)
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 1)

    def test_inference_worker_runs_pose_config_and_emits_events(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "worker_pose.csv")
            cv2 = _FakeCv2(["frame0"], fps=10.0)
            fake_model = _PoseModel([_Result(boxes=_Boxes(), orig_shape=(20, 40))])
            events = []

            exit_code = run_inference_worker(
                {
                    "mode": "pose",
                    "model_path": "model.pt",
                    "video_path": "video.mp4",
                    "csv_path": csv_path,
                    "classes": ["mouse"],
                    "kp_names": ["nose"],
                    "device": "cpu",
                    "batch_size": 1,
                    "total_frames": 1,
                    "fps": 10.0,
                },
                model_factory=lambda _path: fake_model,
                cv2_module=cv2,
                event_writer=events.append,
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(events[0]["event"], "started")
            self.assertTrue(any(event["event"] == "progress" for event in events))
            result_event = events[-1]
            self.assertEqual(result_event["event"], "result")
            self.assertEqual(result_event["rows_written"], 1)
            self.assertFalse(result_event["had_error"])
            self.assertTrue(Path(csv_path).exists())

    def test_inference_worker_cancel_signal_keeps_rows_and_emits_canceled_result(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "worker_cancel.csv")
            cv2 = _FakeCv2(["frame0", "frame1", "frame2"], fps=10.0)
            fake_model = _PoseModel(
                [
                    _Result(boxes=_Boxes(), orig_shape=(20, 40)),
                    _Result(boxes=_Boxes(), orig_shape=(20, 40)),
                    _Result(boxes=_Boxes(), orig_shape=(20, 40)),
                ]
            )
            original_predict = fake_model.predict
            predict_calls = []

            def predict_then_cancel(**kwargs):
                out = original_predict(**kwargs)
                predict_calls.append(kwargs)
                if len(predict_calls) == 2:
                    # Simulate SIGTERM from the Qt owner arriving while the
                    # second batch is in flight; the handler must only set the
                    # flag so the pass stops cooperatively and emits ``result``.
                    inference_worker._handle_cancel_signal(signal.SIGTERM, None)
                return out

            fake_model.predict = predict_then_cancel
            events = []

            exit_code = run_inference_worker(
                {
                    "mode": "pose",
                    "model_path": "model.pt",
                    "video_path": "video.mp4",
                    "csv_path": csv_path,
                    "classes": ["mouse"],
                    "kp_names": ["nose"],
                    "device": "cpu",
                    "batch_size": 1,
                    "total_frames": 3,
                    "fps": 10.0,
                },
                model_factory=lambda _path: fake_model,
                cv2_module=cv2,
                event_writer=events.append,
            )

            self.assertEqual(exit_code, 0)
            result_event = events[-1]
            self.assertEqual(result_event["event"], "result")
            self.assertTrue(result_event["canceled"])
            self.assertFalse(result_event["had_error"])
            self.assertEqual(result_event["rows_written"], 1)
            self.assertEqual(result_event["processed_frames"], 1)
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 1)

    def _pose_worker_config(self, csv_path, frames):
        return {
            "mode": "pose",
            "model_path": "model.pt",
            "video_path": "video.mp4",
            "csv_path": csv_path,
            "classes": ["mouse"],
            "kp_names": ["nose"],
            "device": "cpu",
            "batch_size": 1,
            "total_frames": frames,
            "fps": 10.0,
        }

    def test_inference_worker_keeps_cancel_that_arrived_during_startup(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "startup_cancel.csv")
            cv2 = _FakeCv2(["frame0", "frame1"], fps=10.0)
            fake_model = _PoseModel(
                [
                    _Result(boxes=_Boxes(), orig_shape=(20, 40)),
                    _Result(boxes=_Boxes(), orig_shape=(20, 40)),
                ]
            )
            events = []
            try:
                inference_worker._request_cancel()  # cancel marker seen while loading config

                exit_code = run_inference_worker(
                    self._pose_worker_config(csv_path, 2),
                    model_factory=lambda _path: fake_model,
                    cv2_module=cv2,
                    event_writer=events.append,
                    reset_cancel=False,
                )
            finally:
                inference_worker._CANCEL_REQUESTED = False
                inference_worker._CANCEL_SIGNAL_COUNT = 0

            self.assertEqual(exit_code, 0)
            result_event = events[-1]
            self.assertEqual(result_event["event"], "result")
            self.assertTrue(result_event["canceled"])
            self.assertEqual(result_event["rows_written"], 0)

    def test_inference_worker_main_does_not_reset_startup_cancel(self):
        with TemporaryDirectory() as tmp:
            config_path = os.path.join(tmp, ".inference_config_x.json")
            Path(config_path).write_text("{}", encoding="utf-8")
            with (
                patch("inference_worker.signal.signal"),
                patch("inference_worker.start_cancel_file_watcher") as watcher,
                patch("inference_worker.run_inference_worker", return_value=0) as run,
            ):
                self.assertEqual(inference_worker.main(["--config", config_path]), 0)

            watcher.assert_called_once_with(
                f"{config_path}.cancel", inference_worker._request_cancel
            )
            self.assertEqual(run.call_args.kwargs, {"reset_cancel": False})

    def test_inference_worker_second_signal_forces_exit_and_closes_csv(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "forced.csv")
            cv2 = _FakeCv2(["frame0", "frame1", "frame2"], fps=10.0)
            fake_model = _PoseModel(
                [_Result(boxes=_Boxes(), orig_shape=(20, 40)) for _ in range(3)]
            )
            original_predict = fake_model.predict
            calls = []

            def predict_then_force(**kwargs):
                out = original_predict(**kwargs)
                calls.append(kwargs)
                if len(calls) == 2:
                    inference_worker._handle_cancel_signal(signal.SIGTERM, None)
                    inference_worker._handle_cancel_signal(signal.SIGTERM, None)
                return out

            fake_model.predict = predict_then_force
            try:
                with self.assertRaises(SystemExit) as raised:
                    run_inference_worker(
                        self._pose_worker_config(csv_path, 3),
                        model_factory=lambda _path: fake_model,
                        cv2_module=cv2,
                        event_writer=[].append,
                    )
            finally:
                inference_worker._CANCEL_REQUESTED = False
                inference_worker._CANCEL_SIGNAL_COUNT = 0

            self.assertEqual(raised.exception.code, 130)
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 1)

    def test_inference_worker_writes_segmentation_source_metadata(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "worker_segmentation.csv")
            model = _SegModel([_Result(boxes=_Boxes(), orig_shape=(1080, 960))])
            model.task = "segment"
            events = []

            exit_code = run_inference_worker(
                {
                    "mode": "segmentation",
                    "layer_id": "segmentation",
                    "model_path": "segment.pt",
                    "video_path": "video.mp4",
                    "csv_path": csv_path,
                    "classes": ["mouse"],
                    "device": "cpu",
                    "total_frames": 1,
                    "fps": 29.97,
                },
                model_factory=lambda _path: model,
                event_writer=events.append,
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(events[-1]["event"], "result")
            with open(csv_path, "r", encoding="utf-8", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["video_path"], "video.mp4")
            self.assertEqual(row["model_path"], "segment.pt")
            self.assertEqual(row["image_width"], "960")
            self.assertEqual(row["image_height"], "1080")

    def test_inference_worker_forwards_tracking_and_emits_qc(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "worker_tracked_pose.csv")
            model = _PoseModel(
                [
                    _Result(
                        boxes=_Boxes(
                            xyxy=[[1, 2, 11, 12]],
                            xywh=[[6, 7, 10, 10]],
                            conf=[0.9],
                            cls=[0],
                            ids=[12],
                        )
                    )
                ]
            )
            model.task = "pose"
            events = []

            exit_code = run_inference_worker(
                {
                    "mode": "pose",
                    "model_path": "pose.pt",
                    "video_path": "video.mp4",
                    "csv_path": csv_path,
                    "classes": ["mouse"],
                    "tracking_enabled": True,
                    "expected_animal_count": 1,
                    "requested_tracker": "auto",
                    "resolved_tracker": "bytetrack",
                    "tracker_profile": "fixed_camera_v1",
                    "total_frames": 1,
                    "fps": 10.0,
                },
                model_factory=lambda _path: model,
                cv2_module=_FakeCv2([]),
                event_writer=events.append,
            )

            self.assertEqual(exit_code, 0)
            result_event = events[-1]
            self.assertTrue(result_event["tracking_enabled"])
            self.assertEqual(result_event["tracker_type"], "bytetrack")
            self.assertEqual(result_event["unique_track_ids"], [12])
            self.assertEqual(result_event["frames_with_track_count_mismatch"], 0)

    def test_missing_lap_dependency_has_actionable_error(self):
        with patch.object(inference_runtime.importlib.util, "find_spec", return_value=None):
            message = inference_runtime.tracking_dependency_error()

        self.assertIn("lap>=0.5.12", message)
        self.assertIn("Ultralytics tracking", message)

    def test_inference_worker_runs_depth_config_and_reports_preview(self):
        with TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "worker_depth.csv")
            preview_path = os.path.join(tmp, "worker_depth_preview.mp4")
            cv2 = _FakeCv2([np.zeros((2, 2, 3), dtype=np.uint8)], fps=5.0)
            model = _DepthModel([_DepthResult([[1.0, 2.0], [3.0, 4.0]])])
            events = []

            exit_code = run_inference_worker(
                {
                    "mode": "depth",
                    "layer_id": "depth",
                    "model_path": "yolo26n-depth.pt",
                    "video_path": "video.mp4",
                    "csv_path": csv_path,
                    "preview_path": preview_path,
                    "device": "cpu",
                    "total_frames": 1,
                    "fps": 5.0,
                },
                model_factory=lambda _path: model,
                cv2_module=cv2,
                event_writer=events.append,
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(events[-1]["event"], "result")
            self.assertEqual(events[-1]["preview_path"], preview_path)
            self.assertEqual(events[-1]["processed_frames"], 1)

    def test_inference_worker_rejects_missing_model_path(self):
        events = []

        exit_code = run_inference_worker(
            {
                "mode": "pose",
                "video_path": "video.mp4",
                "csv_path": "out.csv",
            },
            model_factory=lambda _path: None,
            cv2_module=_FakeCv2([]),
            event_writer=events.append,
        )

        self.assertEqual(exit_code, 1)
        self.assertEqual(events[0]["event"], "error")
        self.assertIn("model_path", events[0]["error_message"])

    def test_inference_worker_rejects_model_task_mismatch(self):
        events = []
        model = _SegModel([])
        model.task = "segment"

        exit_code = run_inference_worker(
            {
                "mode": "pose",
                "model_path": "model.pt",
                "video_path": "video.mp4",
                "csv_path": "out.csv",
            },
            model_factory=lambda _path: model,
            cv2_module=_FakeCv2([]),
            event_writer=events.append,
        )

        self.assertEqual(exit_code, 1)
        self.assertEqual(events[-1]["event"], "error")
        self.assertIn("task mismatch", events[-1]["error_message"])


if __name__ == "__main__":
    unittest.main()
