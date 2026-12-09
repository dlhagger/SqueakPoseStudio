import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from squeakpose.workers.mps_autobatch import largest_fitting_batch


class MPSBatchSearchTests(unittest.TestCase):
    def test_largest_measured_fit_including_non_power_of_two(self):
        for images in (1, 2, 13, 64, 127):
            for limit in range(1, images + 1):
                measured = []

                def fits(size):
                    measured.append(size)
                    return size <= limit

                self.assertEqual(largest_fitting_batch(images, fits), limit)
                self.assertIn(limit, measured)
                self.assertEqual(len(set(measured)), len(measured))
                self.assertLessEqual(max(measured), images)

    def test_nothing_fits_or_dataset_empty(self):
        with self.assertRaisesRegex(RuntimeError, "one training image"):
            largest_fitting_batch(8, lambda _: False)
        with self.assertRaisesRegex(ValueError, "training image"):
            largest_fitting_batch(0, lambda _: self.fail("empty dataset was probed"))

    @unittest.skipUnless(os.getenv("SQUEAKPOSE_TEST_MPS_TRAINING") == "1", "opt-in MPS training")
    def test_pose_and_segmentation_train_with_selected_batch(self):
        import torch
        import yaml
        from PIL import Image

        from train_worker import run_training_worker

        self.assertTrue(torch.backends.mps.is_available())
        for task, suffix, label in (
            ("pose", "pose", "0 .5 .5 .5 .5 .4 .4 2 .6 .6 2"),
            ("segment", "seg", "0 .25 .25 .75 .25 .75 .75 .25 .75"),
        ):
            with self.subTest(task=task), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for split, count in (("train", 3), ("val", 2)):
                    (root / "images" / split).mkdir(parents=True)
                    (root / "labels" / split).mkdir(parents=True)
                    for i in range(count):
                        Image.new("RGB", (96, 96), (50 * i, 60, 70)).save(
                            root / "images" / split / f"{i}.png"
                        )
                        (root / "labels" / split / f"{i}.txt").write_text(label + "\n")
                data = dict(path=tmp, train="images/train", val="images/val", names=["mouse"])
                if task == "pose":
                    data["kpt_shape"] = [2, 3]
                    data["flip_idx"] = [0, 1]
                data_path = root / "dataset.yaml"
                data_path.write_text(yaml.safe_dump(data))
                params = dict(
                    task=task,
                    device="mps",
                    data=str(data_path),
                    project=tmp,
                    name="run",
                    batch=-1,
                    epochs=1,
                    imgsz=96,
                    plots=False,
                )
                events = []
                status = run_training_worker(
                    {"model_cfg": f"yolo26n-{suffix}.yaml", "params": params},
                    event_writer=events.append,
                )
                self.assertEqual(status, 0, events)
                self.assertEqual(
                    [e["selected_batch"] for e in events if "selected_batch" in e], [3]
                )
                saved = yaml.safe_load((root / "run" / "args.yaml").read_text())
                self.assertEqual(saved["batch"], 3)
                self.assertTrue((root / "run" / "weights" / "best.pt").exists())
