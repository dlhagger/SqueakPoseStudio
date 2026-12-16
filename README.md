# SqueakPose Studio

SqueakPose Studio is a desktop application for small-animal image annotation,
YOLO dataset creation, model training, prediction review, and video inference.
It uses independent **Keypoints**, **Segmentation**, and **Depth** layers. The
editable layers keep separate labels, classes, dataset/training defaults, and
analysis context; every layer keeps its own model and inference outputs while
sharing the same project images.

The application is built with PyQt6, PyTorch, and Ultralytics YOLO. Model-heavy
operations run in child processes so training, prediction, and inference do not
block the main interface.

[![Tests](https://github.com/dlhagger/SqueakPoseStudio/actions/workflows/tests.yml/badge.svg)](https://github.com/dlhagger/SqueakPoseStudio/actions/workflows/tests.yml)

## Features

- Project launcher with **Create Project** and **Open Project** workflows.
- Pose annotation with per-class bounding boxes, ordered keypoints, templates,
  visibility states, and model-assisted predictions.
- Optional **Continue with ChatGPT** pose proposals from vision-capable OpenAI
  models, with explicit human review and normal point editing before save.
- Segmentation annotation with SAM 3 or SAM 3.1, positive and negative point
  prompts, mask previews, and add/erase brush editing.
- Inference-only depth maps for images, with raw NumPy data, color previews,
  and compact metadata saved together.
- YOLO keypoint/pose and segmentation dataset export with reproducible
  train/validation splits.
- Layer-aware YOLOv26 training for keypoints/pose and segmentation.
- Support for standard YOLO models, existing checkpoints, exact run resume, and
  optional DINO-distilled backbones.
- Single-image prediction and a video reviewer for finding and exporting useful
  frames back into the labeling queue.
- Human behavior labeling with frame-accurate video playback, editable bouts,
  per-animal timelines, autosave, and versioned JSON/CSV exports.
- Video inference across project videos with per-class tracking and per-frame
  CSV output; depth passes also save a colorized MP4 preview.
- Inference quality review that ranks suspicious frames for export back to labeling.
- Pose, segmentation, and combined video analysis with saved scale/ROI setup,
  per-track movement features, and distances between observed instances.
- Qt-free helper modules with unit tests for label, dataset, prediction,
  inference, and training logic.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.14 or newer (`.python-version` selects 3.14; uv downloads it automatically)
- A desktop environment supported by PyQt6
- Optional CUDA or Apple Silicon acceleration
- Optional SAM 3 or SAM 3.1 weights for interactive segmentation prompts
- Optional eligible ChatGPT Plus or Pro account for OpenAI pose proposals

PyTorch package sources are configured in `pyproject.toml`: Windows installs
CUDA 13.4 builds of Torch and Torchvision from the official PyTorch index.
Linux and macOS use PyPI builds. Windows GPU acceleration requires an NVIDIA
GPU from the Turing generation (RTX 20-series) or newer and NVIDIA driver 580
or newer; installing the CUDA build does not detect or upgrade drivers.
Machines without a compatible GPU can use CPU execution. The application
selects CUDA, MPS, or CPU at runtime according to availability.

## Install and Run

From the repository root, create the environment and install the locked
dependencies:

```bash
uv sync --locked
```

Launch the application:

```bash
uv run --locked python squeakpose_studio.py
```

This is a dependency-only uv project; the repository itself is run directly and
is not installed as a Python package. CI uses uv 0.12.2.

Keep research projects outside the repository so image data, local models, and
analysis results stay separate from the application source.

## Projects

At startup, choose **Create Project** or **Open Project**. By default, the
launcher starts in:

```text
~/Documents/SqueakPose Studio Projects
```

A project stores its own images, labels, datasets, training runs, templates,
inference outputs, and UI state. The active editing layer, the YOLO model
selected for each layer, SAM variant and checkpoint path, and layer visibility
choices are restored from project metadata.

New projects receive a default `mouse` pose class with six keypoints. Classes
and keypoints can be changed through the application before labeling begins.

### Project Structure

The application creates the following entries inside each project:

```text
project/
├── videos/                # lightweight links to source videos (or local videos)
├── images_to_label/       # labeling queue
├── images_all/            # images that have been saved or validated
├── labels_all/            # YOLO pose labels
├── labels_seg_all/        # YOLO segmentation labels
├── annotations/
│   ├── keypoints/         # rendered keypoint previews
│   └── segmentation/      # rendered segmentation previews
├── depth maps/
│   ├── images/            # raw float32 .npy maps and JSON metadata
│   └── previews/          # colorized depth-map PNG files
├── datasets/              # exported YOLO pose/segment datasets
├── distillation/
│   └── unlabeled_images/  # optional extracted corpus
├── runs/                  # training and distillation output
├── templates/             # pose annotation templates
├── inference outputs/
│   ├── keypoints/         # keypoint-layer video inference CSV files
│   ├── segmentation/      # segmentation-layer video inference CSV files
│   ├── depth/             # depth CSV summaries and preview videos
│   └── runs/              # manifests linking multi-layer inference passes
├── analysis outputs/
│   └── <video-stem>--<id>/ # collision-resistant per-video analysis results
│       ├── keypoints/      # keypoint-layer analysis
│       ├── segmentation/   # segmentation-layer analysis
│       └── combined/       # joint pose and segmentation analysis
├── analysis settings/
│   └── videos/            # per-video scale points and named ROIs
├── cache/
│   └── video_predictions/ # project-contained Video Reviewer caches
├── logs/
├── classes.txt
├── keypoints.txt
├── class_keypoints.json
├── classes_seg.txt
└── squeakpose_project.json
```

Use **File > Open Project...** to switch projects or **File > Close Project**
to return to the launcher.

Use the **Videos** menu to add, rename, retarget, or remove links to source
videos stored elsewhere. Video links use negligible disk space. Removing or
renaming a link does not modify the source video; a moved or disconnected
source is shown as missing in the video manager.

Operational events and recoverable failures are written as structured JSON
lines to `logs/squeakpose.jsonl` inside the active project. The log rotates at
5 MiB and retains three backups. Opening a different project redirects new log
events to that project's log directory.

Projects use an ownership-token lock at `.squeakpose.lock` so two application
windows cannot write the same project concurrently. A lock is removed during
normal shutdown. If the owning process on the same computer is no longer
running, the application asks before removing the proven stale lock; invalid or
unverifiable locks are never removed automatically. Managed annotation,
dataset, metadata, and log paths are resolved through symlinks and rejected if
they escape the active project. Managed JSON inputs are size-bounded, must be
regular non-symlink files, and are schema-checked as objects where required.

## Labeling

Add source images to the project's `images_to_label/` directory, then select
**Keypoints Layer**, **Segmentation Layer**, or **Depth Layer** from the layer selector.

Switching layers changes what is editable without replacing the other layer's
data. The active layer determines which label directory, class schema, YOLO
model, dataset export, training task, inference destination, and analysis
validation rules are used. Saved annotations from the other layer can remain
visible as dimmed, read-only references and can be toggled with the layer
visibility pills.

The **Keypoints**, **Segmentation**, and **Depth** pills are independent
visibility toggles. For example, while editing Keypoints you can switch the
saved Depth preview on as a translucent image overlay without changing the
active editing layer. Multiple non-active layers can be visible together, and
their visibility choices are saved with the project.

Image filenames must have unique stems, including across extensions and letter
case. For example, `frame.jpg`, `frame.png`, and `Frame.jpg` cannot coexist in
one labeling queue because each would map to the same YOLO label name. The
application excludes conflicting files until they are renamed.

The main window has a central image canvas and two sidebars:

- Left: image navigation, layer/class/instance controls, annotation modes, and
  the active layer's OpenAI, SAM, or Depth assistant/display panels.
- Right: Video Reviewer, Project Models & Inference, Dataset & Training, and
  the active layer's **Run Analysis** control. Depth shows Project Tools and
  hides unsupported training and analysis controls.

The image browser can show all, labeled, or unlabeled images. Saving an image
writes its active-layer labels, copies the image into `images_all/`, and
renders an overlay into `annotations/`. These outputs are staged and committed
together, so a failed save does not replace an existing annotation.

Use **Labels → Delete Unlabeled Images…** in the menu bar to clean up the project.
The confirmation shows how many images qualify. **Show Details** lists their
queue, stored, and exported train/validation copies before permanent deletion.
An image is kept if any layer has a saved label, depth output, or annotation
preview. Empty label files also protect intentional background examples.
The current image is kept while it has annotation edits in progress.

Choose **Labels → Transfer Segmentation Boxes to Keypoints…** to process the
whole project's saved segmentation labels, including images outside the current
browser filter. Each mask supplies a tight box. SqueakPose matches classes by
name and asks once per source class when you need to choose a destination.
Existing keypoints keep their coordinates and visibility. When several animals
could match a box, you can review the pairing or skip that image.

The command saves each image in `images_all/`, its keypoint label in
`labels_all/`, and a preview in `annotations/keypoints/`. New boxes open with
unplaced keypoints. Pose export marks any points still missing as invisible.
Canceling keeps the images
already saved. The completion dialog lists any images that need attention.

### Labeling multiple instances

The same workflow supports mice, marbles, or any other project class.
The default class-based workflow is unchanged. To label two or more mice of the
same class, enable **Multiple instances** in the Annotation panel. Label the first
mouse normally, select **Add instance** (or **Shift+I**), then draw the next mouse's box and
keypoints, or prompt and accept its segmentation mask. Choose an instance in the
instance selector to edit it; other same-class animals remain visible as dimmed
references. Canvas badges show the class name; the instance selector retains numbered
entries such as `mouse 1` and `mouse 2`. **Delete instance** removes only the selected instance after confirmation.
Unfinished keypoint instances can be switched without losing their placed points.
Accept or cancel a SAM preview before switching segmentation instances.
Undo applies to edits of the selected animal; switching animals starts a fresh
edit history, as switching classes does in the original workflow.

In this mode, prediction retains all usable same-class detections. Applying them
asks before replacing existing annotations in the active layer. Complete each
animal's keypoints (mark unavailable points invisible), review that every animal
has been included, then save. Completion checks the annotated animals rather than
requiring every configured class to appear. Automatic class advancement is disabled.
Two actions use saved segmentation masks in the same image coordinates:

- **Create Instances from Segmentation** creates one pose box per mask of the
  selected class. Place keypoints afterward. If that class already has poses,
  confirmation is required because creating new instances replaces its existing
  boxes and keypoints. Other classes are preserved.
- **Replace Boxes from Segmentation** keeps the existing instances and every
  keypoint coordinate and visibility value. It automatically associates existing
  keypoint groups with saved masks using keypoint locations inside the mask
  polygons, with box overlap and proximity as fallback evidence. Instance numbers
  and labeling order do not matter. Overlapping boxes alone do not require review.
  A chooser appears only when the available geometry does not clearly separate
  the objects: blue is the current box, gold is the proposed mask box. Different
  pose/mask counts are reported without replacing boxes.

Both actions leave edits unsaved. Every pose instance must have all configured
keypoints placed or explicitly marked invisible before saving; imported empty
keypoint sets are drafts, not invisible ground truth.

Saving and exporting keep standard YOLO labels: one row per animal, with the same
class ID for all mice. The keypoint schema is per animal and does not change when
more animals are added. Pose and segmentation remain separate datasets and
training tasks. Internal instance IDs distinguish annotations only during editing;
they are regenerated when YOLO files are loaded and do not establish identity
across images or link animals between layers. Video track IDs are separate;
combined analysis can associate pose and segmentation tracks using observed
geometry, but does not establish permanent experimental identities.

Existing single-animal projects need no migration. This version preserves repeated
same-class rows when opening multi-animal files, and enables the instance controls
automatically. Earlier SqueakPose versions only retain one annotation per class
when editing, so keep a separate copy before editing multi-animal labels with an
older version. The YOLO file format remains compatible with normal training tools.

### OpenAI pose assistant (experimental preview)

The Keypoints workflow includes an **OpenAI Pose Assistant** panel in the left
sidebar. Select **Continue with ChatGPT** to authorize SqueakPose Studio in the
system browser. After sign-in, choose one of the vision-capable models available
to your account and select **Auto-label Current Image**. Each installation uses
the user's own eligible ChatGPT Plus or Pro account and plan allowance; no API
key is required.

The assistant searches the full image for **all instances of the selected class**,
returning a separate bounding box and the configured ordered keypoints for each.
One object produces one editable instance; five objects produce up to five model
proposals for review. Classes with no keypoints receive box-only proposals. A
no-instance response leaves existing annotations unchanged.

SqueakPose shows the number of proposed instances and asks before applying them.
Acceptance replaces all existing instances of the selected class on this image,
while preserving other classes. Multiple proposals automatically enable
**Multiple instances**. Use the instance selector or **I** to review and edit each
object independently, then **Save**. Proposals remain unsaved until then. Rejecting
a response leaves the annotations unchanged. Instance numbering follows bounding-box
centers from left to right, then top to bottom; these numbers are not persistent
animal identities. Treat every proposal as a starting point requiring human review,
including checking for missed or duplicate objects and misplaced keypoints.

The panel keeps the model selector, Auto-label action, and result status visible.
Expand **Account & usage** for account details, reconnect/sign-out controls,
exact token counts for the last request and current session, and **Manage Usage**. These counts describe completed requests; the app does not attempt to
calculate or impose a remaining-plan cap.

Auto-label sends the current image, class name, and keypoint names to OpenAI for
that request. Only use images that you are authorized to share with OpenAI.
Requests are stateless (`store: false`, `stream: true`) and do not grant the app
access to ChatGPT conversations or the user's API key. OAuth credentials are
stored outside SqueakPose projects in an owner-only application configuration
file and are never written into a project or this repository. **Sign Out**
revokes the refresh token when supported and always disables local token use.

This feature follows OpenAI's open-source, locally hosted
[ChatGPT plan usage flow](https://developers.openai.com/siwc/token-sharing-open-source).
Paid or remotely hosted distribution has a separate eligibility path; see the
current OpenAI documentation before changing how the application is distributed.

### Keypoints Layer

For each active class:

1. Draw one bounding box.
2. Place the class's keypoints in their configured order.
3. Set keypoint visibility when a point is occluded or not visible.
4. Save the completed annotation.

Keypoint labels use the YOLO pose format and are written to
`labels_all/<image-stem>.txt`. Visibility values are:

- `2`: visible
- `1`: labeled but occluded
- `0`: not visible

Pose templates can be saved and applied per class. Once the project contains
labels, the existing class/keypoint schema is protected from removal, renaming,
or reordering because those changes would invalidate saved rows. New entries
can still be added.

### Segmentation Layer

Segmentation classes are stored in `classes_seg.txt`. SAM weights are not
included in this repository.

To use segmentation:

1. Choose **SAM 3** or **SAM 3.1** in the **SAM model** selector and click
   **Download SAM 3** or **Download SAM 3.1** to fetch its official Hugging Face
   checkpoint into the project.
   New projects default to SAM 3.1. If the selected checkpoint already exists,
   the button becomes **Load SAM 3** or **Load SAM 3.1** and warms it without
   downloading again. Downloads also warm the model immediately.
   You can also place compatible `sam3*.pt` or `sam3*.pth` weights in the
   project root, or use **Load SAM** to select a checkpoint manually.
2. Select **Segment Prompt (2)**. Use left-click prompts for foreground and
   right-click prompts for background.
3. Select **Run (G)** to generate a preview.
4. Select **Accept** (Shift+Enter), then optionally refine the accepted mask in
   **Edit Mask (E)** mode.
5. Save the completed masks.

Both official checkpoints are gated. Accept access at the appropriate page and
sign in with `uv run --locked hf auth login` from the repository root (or set
`HF_TOKEN`) before downloading:

| Model | Repository | Checkpoint | Access page |
| --- | --- | --- | --- |
| SAM 3 | `facebook/sam3` | `sam3.pt` | [SAM 3](https://huggingface.co/facebook/sam3) |
| SAM 3.1 | `facebook/sam3.1` | `sam3.1_multiplex.pt` | [SAM 3.1](https://huggingface.co/facebook/sam3.1) |

The saved checkpoint path takes priority during autoloading, including manual
checkpoints. Otherwise the application prefers the selected variant in the
project root, then other compatible weights. Existing projects with only
`sam3.pt` keep using SAM 3. The selector is saved in project preferences.
Both checkpoints load through Ultralytics SAM; the declared minimum is
Ultralytics 8.4.148. SAM 3.1 uses image/point-prompt prediction; SqueakPoseStudio does
not use SAM 3.1 Object Multiplex video tracking. Accepted polygons are written
in YOLO segmentation format to `labels_seg_all/<image-stem>.txt`.

SAM model loading and prompt inference run in a persistent child process rather
than the Qt process. The worker keeps one model warm, correlates replies to the
current request and image, and is stopped deterministically when the project or
application closes. A result produced for an image that is no longer displayed
is discarded instead of mutating the new frame.

In mask edit mode, left-drag adds to a mask and right-drag erases from it.

### Depth Layer

The Depth layer is an inference-only, model-assisted labeling tool in the MVP,
similar to SAM for Segmentation. In the left-side **Depth Assistant** panel,
choose a compatible checkpoint or use the YOLO26 Depth menu to choose `n`,
`s`, `m`, `l`, or `x`. Built-in models are
downloaded by Ultralytics the first time they are used if not already cached;
larger variants trade additional compute for better benchmark accuracy.

Select an image and run **Predict**. A successful prediction saves:

- `depth maps/images/<image-stem>.npy`, the raw float32 depth map;
- `depth maps/images/<image-stem>_depth.json`, model and range metadata; and
- `depth maps/previews/<image-stem>_depth.png`, the colorized display image.

The displayed colors use inverse depth so nearer regions appear brighter. The
stored numeric values remain unchanged and are labeled `model_default`; the
MVP does not perform scene-specific scale calibration or depth-map editing.
The separate **Depth Display** panel switches between the original image,
standalone depth map, and a blended overlay. **Depth Range** reports the saved
2nd–98th percentile range and median in meters so unusually compressed or
extreme predictions are easier to spot.

While viewing the Depth layer, right-click any image pixel to sample its raw
`.npy` depth value. Numbered markers remain visible for up to six probes, and
the Depth Range panel lists their pixel coordinates, values in meters, and the
absolute difference between the two most recent valid samples. This supports
quick comparisons between an animal mask and nearby background; **Clear
Probes** removes the current markers.

When saved keypoints are toggled on in the Depth layer, each visible keypoint
label also includes the aligned raw depth (for example, `nose · 0.842 m`).
This is a display-only spot check and does not modify the keypoint annotations.

### Main Shortcuts

| Shortcut | Action |
| --- | --- |
| `1` | Pan/zoom mode |
| `2` | Bounding-box mode or segmentation prompt mode |
| `3` | Keypoint mode |
| `4` | Model prediction mode |
| `S` | Save |
| `Z` | Undo |
| `P` / `N` | Previous / next image |
| `K` | Skip to next unlabeled image |
| `Ctrl+Enter` / `Cmd+Enter` | Complete and open next unlabeled image |
| `Delete` / `Backspace` | Delete selected annotation |
| `Escape` | Cancel the current draw or SAM prompts |
| `Space` | Temporarily pan |
| `V` | Toggle selected keypoint visibility |
| `0` | Mark the next keypoint invisible |
| `Shift+0` | Mark the selected keypoint invisible |
| `A` | Apply the active pose template |
| `C` | Select the next class |
| `I` | Select the next instance of the current class (Multiple instances mode) |
| `Shift+I` | Add another instance of the current class |
| `G` | Run SAM |
| `X` | Reset SAM prompts and preview |
| `Shift+Enter` | Accept the SAM preview |
| `E` | Edit the accepted segmentation mask |
| `,` / `.` | Decrease / increase segmentation brush size |
| `L` | Toggle keypoint labels |
| `=` / `-` | Increase / decrease keypoint marker size |
| `]` / `[` | Increase / decrease keypoint label size |
| `R` | Reset zoom |

## Dataset Validation and Export

Use **Validate Labels** before export to normalize the active layer's label
files. Validation:

- creates a backup before the first rewrite;
- clamps normalized coordinates;
- pads missing pose keypoints as invisible;
- removes invalid rows;
- moves empty or completely unusable label files into a timestamped quarantine
  directory beside the active label directory; and
- ensures labeled images are available in `images_all/` when a matching queue
  image exists.

Use **Export Dataset** to choose a training ratio and deterministic shuffle
seed. Only images with usable labels for the selected layer are
included; images without matching labels are skipped and reported in the export
summary. Pose and segmentation rows are normalized again while the staged
dataset is built, so exported files match the current class/keypoint schema.
Exports are written under:

```text
datasets/pose/
datasets/segment/
```

The Keypoints layer exports YOLO pose labels, and the Segmentation layer exports
polygon labels. Each dataset contains YOLO `images/train`, `images/val`, `labels/train`,
`labels/val`, and `dataset.yaml` entries.

Pose dataset YAML files include class names, keypoint names, keypoint shape, and
flip indices inferred from `left` and `right` keypoint names.

Exports are built in a temporary directory first. Replacing an existing dataset
only occurs after all image/label copies and `dataset.yaml` generation succeed.
Canceling or failing an export leaves the previous dataset unchanged.

Use **Project Health** to inspect image counts, usable labels, orphan labels,
ambiguous stems, likely numbered image copies, worker config files, and stale
transaction artifacts. Its cleanup prompt removes only transaction staging
paths; it does not delete images, labels, worker configs, or transaction backups.
When a project opens, SqueakPose automatically restores a missing target only
when exactly one recognized transaction backup exists. Conflicting or ambiguous
backups are preserved for manual review, and recognized staging files are removed
only after confirmation.

## Training

Open **Train Model** after exporting a dataset. Training is locked to the active
layer so a segmentation dataset cannot accidentally be launched as pose
training, or vice versa. The dialog supports:

- YOLOv26 `n`, `s`, `m`, `l`, and `x` model sizes;
- standard YOLO initialization;
- task-compatible DINO distillation exports for Keypoints and Segmentation;
- fine-tuning from an existing YOLO checkpoint; and
- exact resume from a run containing `weights/last.pt`.

The optional **Run name** field is passed to Ultralytics as its supported
`name=` training argument. Unsafe path characters are normalized, blank input
uses the model-derived default, and repeated names are numbered rather than
overwriting an existing run.

Training runs in a child process and reports structured Ultralytics lifecycle
events to the dialog. The Overview tab shows overall and current-epoch progress,
ETA, task-specific precision/recall/mAP, combined training loss, and an epoch
history table. The Console tab retains readable setup and diagnostic output while
collapsing terminal carriage-return animations into stable lines. Results are
stored under the active project's `runs/train/<task>/` directory.
The dialog blocks dataset/task mismatches before launch, and each worker checks
the loaded model's Ultralytics task before prediction, review, inference, or
training begins.

Device selection prefers CUDA, then MPS, then CPU. CUDA uses Ultralytics AutoBatch.
On MPS, **Auto** tests increasing batch sizes on labeled training examples and
passes the largest tested fit to Ultralytics. The target is 90% of Metal’s
recommended working set, subject to any lower MPS allocator limit. The training
log shows the budget and selected batch. Enter a positive batch size to skip
the probe. Exact resume uses the batch saved in the checkpoint.

From the **Keypoints** layer, use **Distillation** in the Dataset & Training
panel to create an unlabeled image corpus from project videos and launch DINO
distillation. Images
default to `<project>/distillation/unlabeled_images/`, and outputs are stored
under `<project>/runs/distillation/<run-name>/`. The GUI requires confirmation
before extracting frames and supports sampling intervals and per-video limits.
Choose **Keypoints** or **Segmentation** before starting a run; the matching
YOLO pose or segmentation student is selected automatically, and the resulting
export appears only in the compatible layer's Train Model dialog. The
project-aware command-line entry point is `distillation/distiller.py`.

Capped video sampling spreads frames across the full recording. Precision defaults
to `auto`; batch size 64 with two accumulation steps gives an effective batch size
of 128. Local YOLO checkpoint/config files can be used as the student.
The **YOLO26 size** selector offers Nano (default), Small, Medium, Large, and
Extra Large for both tasks. Select **Custom model** to enter a model identifier
or browse for a local file. The effective batch size updates as you change the
batch and accumulation controls; batch size is not automatically tuned to GPU memory.

For interrupted runs created with this version, select the same run name and
enable **Resume** (CLI: `--resume-interrupted`). This restores the saved settings
and requires `checkpoints/last.ckpt`; keep the original corpus unchanged. Runs
created before settings were saved cannot be resumed through this interface.
**Overwrite** starts fresh and preserves the previous run in a `.backup-...`
directory. Interrupted exports remain available for supervised training. Keep
the adjacent `.squeakpose.json` file with an interrupted run: it stores its task
and resume settings until the run completes.

## Prediction and Video Review

Use **Project Models…** to assign `.pt`, `.yaml`, or `.onnx` prediction models
to the Keypoints and Segmentation layers. The selections are remembered with
the project. SAM and Depth use their dedicated model-assistant panels on the
left side of the labeling window. The SAM checkpoint assists interactive mask
labeling; video inference uses the configured YOLO prediction models.

Single-image prediction applies the best prediction for each class by default.
With **Multiple instances** enabled, it preserves every usable instance. Video
Reviewer also preserves every instance, including repeated classes.
Pose predictions populate boxes and keypoints; segmentation
predictions populate boxes and masks; depth prediction saves and displays a
dense map.

The **Video Reviewer** supports `.mp4`, `.mov`, `.avi`, and `.mkv` files. It
can:

- run every configured project prediction model sequentially over the same
  selected frame range, with configurable stride, batch size, and confidence
  thresholds;
- cache predictions inside the active project without modifying source-video folders;
- display Keypoints and Segmentation predictions together, with independent
  overlay visibility controls; and
- export the current, random, low-confidence, or high-confidence frames into
  the active project's labeling queue.

When both model passes are available, low/high-confidence export first asks
which prediction layer to rank, then asks for a class or balanced-by-class
selection within that layer.

Exported frame names include a short identifier derived from the source video
path, preventing same-named videos from being mistaken for one another.

Video Reviewer displays every pose instance with its own box and keypoints.
Prediction caches created before multi-instance support are ignored and require
**Predict Range** again; saved labels and inference CSVs are unaffected.

Video Reviewer shortcuts include:

| Shortcut | Action |
| --- | --- |
| `Left` / `Right` | Previous / next frame |
| `E` | Export current frame |
| `Shift+E` | Export lowest-confidence frames |
| `Shift+H` | Export highest-confidence frames |
| `Shift+R` | Export random frames |
| `+` / `-` | Zoom in / out |
| `R` | Reset zoom |

### Review existing inference outputs

Use **Videos > Review Inference Quality…** to inspect results already written by
video inference. Choose the Keypoints/Pose or Segmentation layer and the model
whose outputs you want to review. The scanner uses the newest successful output
for each matching video/model/layer, rather than rerunning prediction.

Rank by overall quality priority, detection confidence, or pose keypoint
confidence. Filters narrow the list by video, severity, and reason, including
missing/extra detections, track-count mismatches, and track changes. Preview a
candidate, then use **Export Selected to Labeler** or **Export All Shown** to add
original frames to the labeling queue for correction. This is separate from
Video Reviewer's **Predict Range** workflow.

## Human Behavior Labeling

For installation, labeling instructions, and submitting work, see the
[behavior annotation guide](docs/behavior-labeling/README.md).

Open **Videos > Label Behaviors…** to annotate behavior without a behavior model.
On first open, **Define behaviors** lets you enter your target behaviors and optional
start/stop criteria. Add at least one behavior, then select **Save behaviors & continue**.
The dropdown contains only your defined behaviors. Unmarked frames remain unlabeled. Projects with the earlier default list get a one-time review step.
Use **Behaviors…** in the toolbar to review or change the list later.

Choose a linked project video or **Browse…** to open a recording. Behavior labels
use **zero-based source frame indices**, matching inference and per-frame analysis
outputs. The playhead and start/stop controls show frames; timestamps are supplementary.

Opening reads the compressed video samples' presentation timestamps to establish
the frame lookup, without decoding every image. B-frame samples are put in
presentation order. The lookup is rebuilt on each opening and held only in memory;
no persistent frame cache is read or written. Saved behavior labels remain separate.
Images are decoded on demand for playback and seeking.
The reader verifies the displayed frame's timestamp against the lookup. This fast
path supports MP4/MOV, MKV/WebM, and AVI with the supported frame-packet codecs
(H.264, HEVC, AV1, VP8/9, MJPEG, FFV1). MP4/MOV also supports MPEG-4 Part 2
(`mp4v`). Unsupported or ambiguous layouts report an
error rather than guessing frame numbers from time × FPS. Incomplete MP4 copies
are rejected before indexing. Playback is silent.

Video decoding runs in a separate process to avoid the macOS OpenCV/PyAV library
conflict. The source video is never modified. Timestamp-only labels from the
previous MVP are mapped back to exact frame boundaries on reopening; mismatches
are reported without rewriting the labels.

1. Choose an animal and one of your defined behaviors.
2. Play, scrub, or step to the first frame and select **Mark Start** (`I`).
3. Move to the final included frame and select **Mark End** (`O`).
4. Select **Add Interval**. A colored interval and timestamped table row appear;
   the change is saved immediately to the project.

`Space` toggles playback, left/right arrows step one frame, and keys `1`–`9`
select behaviors. Shortcuts do not intercept typing in text or frame fields.
Click a table row or colored interval to seek to it and edit it. Adjust the first
and last included frames, change the label or notes, and select **Update Interval**.
You can also drag timeline edges, zoom around the playhead, delete intervals, or
split a selected interval at the current frame. **Undo** and **Redo** save their
changes as well. Unapplied editor changes are drafts, and closing or replacing
them asks before discarding them.

Different behaviors can overlap for the same animal. For example, save **Rearing**
on frames 100–150, then add **Turning** on frames 120–130. Each behavior has its
own timeline row. Click a row's colored interval to edit that bout independently.
Bouts of the same behavior can meet at a frame boundary. Each frame can belong to
only one bout of that behavior per animal. Legacy **Other** and **Unscorable**
intervals remain exclusive for that animal. Gaps remain **unlabeled** and carry
no automatic negative training label.
Animal names are assigned manually and do not
establish a relationship with inference track IDs. Saved keypoint and segmentation
inference can be displayed over the source video; behavior prediction is not part
of this workspace.

The behavior dropdown uses the project list, including when reopening an already
annotated recording. Removed behaviors remain attached to their saved intervals;
they appear as **(saved label)** only when editing one of those intervals.
**Behaviors…** edits the active project list. Existing intervals keep their frame
boundaries and notes. Updated project definitions are applied when a recording opens.
Animal IDs are local to each recording. Reopening the same source restores its labels and playback position.
New sources use a bounded head/tail sample hash plus file size and modification
time, avoiding a full-file hash in addition to the frame lookup. Renames and
moves preserving those attributes retain the identity. Changing the contents or
modification time may create a new source. This is explicitly recorded as
`sampled_sha256_stat_v1`, not a full-file checksum. Existing full-SHA-256 label
files for the same path/name are verified and reused; that legacy verification
can still require reading the file, but does not decode it.

### Saved inference overlays

Opening a video automatically finds the newest successful keypoint and segmentation
outputs recorded in the project's inference run manifests. Each layer has a separate
switch beneath the video. Hover over a switch to inspect its CSV, model, and run.
The labels on the image identify inference tracks; they do not assign the manually
selected annotation animal to a track.

CSV frame lookups load in the background while the video remains available for
labeling. The lookup stays in memory; only the current frame's detections are read
for display. Both layers use source frame numbers, including the legacy segmentation
`frame` column. Frames without detections show no overlay. Changing the viewed frame
clears the previous overlays immediately.

If either result is missing, the workspace names the missing layer and asks you to
**Run Inference** for that video, then reopen it. You can continue labeling the raw
video. Unreadable, changed, or incompatible inference files produce an inline message
without preventing manual annotation. This feature displays saved results and does
not run a model automatically.

### Behavior annotation files

Autosave uses `behavior labels/<video_id>.json`; reusable definitions live in
`behavior labels/catalog.json`. Writes are atomic. Malformed or unsupported saved
files produce an error and are not replaced with empty labels.

**Export JSON…** writes the complete, model-independent record. **Export CSV…**
writes one row per interval, including behavior definitions and subject names.
Exports include unscorable intervals explicitly; filter `kind == "behavior"`
before treating rows as behavior targets. An empty CSV still includes its header.
The MVP exports annotations; external annotation import is not yet supported.

JSON and CSV use annotation format version 3 when two behaviors overlap for
the same animal. Other recordings export as version 2 for compatibility.
Version 1 annotations remain readable.

- `format` identifies `squeakpose.behavior_annotations`. The `schema_version` field records the version.
- `video`: ID and `identity_method`, source filename/path, frame count,
  source time-base numerator/denominator, first PTS, source endpoint,
  and the method used to determine the endpoint.
- `behaviors`: stable IDs, names, colors, and operational definitions.
- `subjects`: recording-local IDs and human-assigned names.
- `intervals`: annotation ID, subject ID, behavior ID (null for unscorable),
  `kind`, frame boundaries, supplementary PTS boundaries and seconds/duration,
  `end_time_method`, and notes.
- `resume_frame`: last saved playback frame, with supplementary `resume_pts`.
  Unannotated time is `unreviewed`.

Frame indices are **zero-based**, with `start_frame` inclusive and
`end_frame_exclusive` exclusive. New labels always include frame numbers.
Legacy timestamp-only records remain readable but require exact frame resolution
before further editing in the frame-based workspace. The GUI marks the last *included* frame; the exported
end is the boundary after that frame. End timestamps represent that boundary, not the
start time of the last included frame. For a PTS value `p`, video-relative seconds
are `(p - first_pts) * time_base_num / time_base_den`. PTS and the rational time
base preserve source timing; decimal seconds are convenience fields. This works
with variable-frame-rate video without deriving time from nominal FPS. When a
final-frame duration is absent, the stream endpoint is used; failing that, the
preceding frame duration is used and flagged in the interval's `end_time_method`.
Missing or non-increasing timestamps encountered during playback produce an error;
the tool does not skip them and silently renumber frames.

The CSV includes `schema_version`, `video_id`, `video_filename`, `subject_id`,
`subject_name`, `annotation_id`, `kind`, `behavior_id`, `behavior_name`,
`behavior_definition`, `start_frame`, `end_frame_exclusive`, `start_time_s`,
`end_time_s`, `duration_s`, `start_pts`, `end_pts`, `time_base_num`,
`time_base_den`, `first_pts`, `notes`, and `end_time_method`.

## Video Inference

Select **Inference** in the right sidebar, choose one or more project videos
(or use **Browse for Video…**), and confirm the tracking settings for each.
Video inference runs every configured project prediction model sequentially,
starting with the active layer. Each layer writes its own compatible CSV, and a
run manifest links the passes.
Depth inference writes one summary row per frame and a colorized preview MP4.
If one pass fails, completed output from the other layers is retained.

Inference tracks and exports **every class and instance**. No subject selection
is required. ByteTrack and BoT-SORT run independently for each class, so overlap
cannot associate a mouse detection with an object track. Track IDs are local to
a model pass; they are not permanent experimental identities.

**Expected tracks** is an optional total count across all classes. Its default,
`0`, disables count checks. For one mouse and two objects, enter `3` if you want
a total-count check. Class-specific expectations are not currently configured.
CSV `tracks_in_frame` and `total_tracks_in_frame` count all confirmed tracks.
Older CSVs that record `subject_class` retain their original subject-count meaning.
**Auto** chooses ByteTrack for an expected count of 0 or 1 and BoT-SORT for
larger counts; either tracker can also be selected explicitly. Tracked inference
processes frames sequentially to preserve tracker state.

Pose output includes frame/time metadata, class and confidence, bounding boxes,
tracking IDs when available, speed values, and absolute/normalized keypoint
coordinates with confidence. Segmentation output includes detection metadata,
boxes, and mask polygons. Frames without detections receive an explicit
no-detection row.

Closing a window with an active worker terminates the child process before the
window exits and removes its temporary config file. Canceled inference keeps
already-written CSV rows and reports the output as partial. Worker configs use
unique names inside the active project, are readable only by their owner on
supported platforms, and are rejected if they are symlinks, non-files, or
unexpectedly large.

## Analysis

Open **Run Analysis** from the right sidebar while in Keypoints or Segmentation.
Select a **Project video** to load its available inference outputs. The **Analyze**
selector offers **Pose only**, **Segmentation only**, and, when both passes are
available, **Both — Pose + Segmentation**. Both is selected by default when
available. Status badges show completed pose, segmentation, and combined analyses.
Use **Other…** to select an external inference CSV matching the layer from which
Analysis was opened; the app detects its source video or asks you to select one.
Depth analysis is not currently supported.

Click two scale points and enter their real-world separation in millimeters,
then select **Polygon ROI** and click its vertices. Click the first vertex or
press Enter to finish, Backspace to undo a vertex, and Escape to cancel. Name the
completed ROIs in the list; their order determines precedence where they overlap.
Scale points and ROIs are saved automatically per project video under
`analysis settings/videos/` and restored when that video is reopened. Choose
smoothing, plots, annotated-video, and optional UMAP/HDBSCAN clustering/clip
settings before running. Analysis opens in
its own window; project editing and project switching are paused until it closes.

Results are published under `analysis outputs/<video-stem>--<id>/keypoints/`,
`segmentation/`, or `combined/`. A failed or canceled rerun preserves previously
published results. Output files depend on the selected mode:

| Mode | Main outputs |
| --- | --- |
| Pose only | `analysis_features.csv`, `analysis_summary.json` |
| Segmentation only | `analysis_features.csv`, `analysis_summary.json`, `segmentation_detections.csv` |
| Both | `analysis.csv`, `summary.json`, `analysis_manifest.json` |

ROI summaries, plots, annotated videos, and behavior-cluster clips are optional
additional outputs. **All classes** publishes a merged `analysis_features.csv`
and `analysis_summary.json`; combined mode also provides the combined filenames
above. Original track IDs and an `analysis_class` column keep classes distinct.

### Classes, tracks, and movement

**Class to analyze** lets you choose **All classes** or a single class such as
`mouse` or `object`. This choice does not rerun inference. All-class results
share one table, grouped summary, and `plots/` directory; no per-class data
folders are published. Segmentation analysis retains all classes in
`segmentation_detections.csv`, with track IDs and flags identifying detections
used for movement. Both pose and segmentation movement features use the selected
class, independently per track. Pose keypoint coordinates and confidences remain
attached to their original instance. Untracked multi-instance pose rows are kept
without assuming that detection order establishes identity; their movement
remains undefined until tracks are available. Gaps and track changes reset
smoothing and derivatives; they receive no inferred movement. Summary output
includes per-track distances and coverage.
The `center_distances` column in `analysis_features.csv` is a JSON list of all
other observed instances in the same frame, with their class, original track ID,
detection index, and distances in pixels and millimeters. It uses unsmoothed mask
centroids, falling back to geometric box centers. The companion column
`center_distances_smoothed` uses the existing filtered centers with the same target
identifiers and distance units. It remains blank when filtered centers are
unavailable; raw coordinates are never substituted for filtered coordinates.
With smoothing disabled, both columns agree. `[]` means no other valid center
was observed; a blank cell means the row has no measurable center. Missing
instances are not imputed. **All classes** includes cross-class and same-class
pairs; a single-class analysis includes only that class's instances.

Mixed-class CSVs can be analyzed by choosing a class, including older exports
without subject metadata. Mouse–object interaction measurements and manual
identity corrections remain separate work.

### Combined pose and segmentation

Combined analysis associates independent layer tracks using temporal overlap and
box geometry. The merged table retains original pose/segmentation track IDs and
analysis-local `animal_id` values. Centroids prefer segmentation masks, then
segmentation boxes, then pose boxes; mask bounds supply segmentation box geometry.
Prediction quality flags are diagnostic and do not remove measured rows. These
associations should be reviewed where tracks fragment or objects overlap; they
are not persistent identities across videos.

### Example notebook

`analysis_toolset/analysis_toolkit.ipynb` contains the exploratory analysis
notebook. Its saved outputs are cleared, and the demo CSV uses portable
placeholder paths for the source video and model. The source video and checkpoint
are not bundled. Open the notebook from `analysis_toolset/` so its example CSV
path resolves, or update `csv_path` to your own inference CSV. Video-dependent
cells require the matching source video. The desktop Analysis workflow uses the
application's analysis services and workers rather than executing the notebook.

## Repository Layout

```text
squeakpose_studio.py       Backward-compatible launcher and import facade
squeakpose/                Extracted application package
squeakpose/app.py          QApplication setup and startup
squeakpose/core.py         Canonical Qt-free core helpers
squeakpose/depth_ops.py    Canonical depth-map validation and persistence
squeakpose/project/        Canonical project paths and metadata persistence
squeakpose/annotation/     Qt-free annotation state and reusable views
squeakpose/services/       Workflow planning, file coordination, and transactions
squeakpose/workers/        Worker protocol and process lifecycle helpers
squeakpose/ui/             Main window and feature dialogs
squeakpose/ui/main_window.py  Main annotation window
squeakpose/ui/video_reviewer.py  Video review and frame export
squeakpose/ui/training_dialog.py  YOLO training configuration
squeakpose/ui/distillation_dialog.py  DINO corpus and training workflow
squeakpose_core.py         Compatibility imports for squeakpose.core
label_io.py                Compatibility imports for annotation serialization
dataset_builder.py         Compatibility imports for dataset YAML generation
dataset_ops.py             Compatibility imports for service dataset operations
depth_ops.py               Compatibility imports for squeakpose.depth_ops
prediction_ops.py          Compatibility imports for prediction serialization
inference_ops.py           Compatibility imports for inference runtime
predict_worker.py          Persistent single-image prediction process
sam_worker.py              Persistent interactive SAM assistant process
squeakpose/workers/sam3_download.py  One-shot official SAM checkpoint downloader
video_review_worker.py     Video review prediction process
inference_worker.py        Video inference process
analysis_ops.py            Pose, all-class analysis, and output transactions
segmentation_analysis_ops.py  Segmentation geometry and movement analysis
unified_analysis_ops.py    Combined pose and segmentation analysis
analysis_worker.py         Analysis child process
analysis_dialog.py         PyQt6 analysis dialog
train_worker.py            Ultralytics training process
tests/                     Unit test suite
tests.py                   One-command runner for all checks (`uv run tests.py`)
analysis_toolset/          Example inference analysis notebook
distillation/              Project-aware DINO distillation entry point
fonts/                     Bundled Fira Sans interface font (SIL Open Font License)
```

`squeakpose_studio.py` remains the compatible direct launcher while UI
responsibilities are incrementally moved into the `squeakpose` package. Project
formats and worker entry points remain backward compatible during this
transition.

See [ARCHITECTURE.md](ARCHITECTURE.md) for module ownership, worker protocol contracts,
project-data guardrails, and the contribution path for new workflows.

## Development Checks

Run every check (Ruff lint, Ruff format, mypy, and the unit tests) with one command:

```bash
uv run tests.py          # run all checks and print a pass/fail summary
uv run tests.py --fix    # apply Ruff's lint fixes and formatting first
```

`tests.py` uses the same locked dependency groups as CI and sets the offscreen Qt
platform for the tests. The individual commands are listed below.

Install the locked developer tools without the application dependencies:

```bash
uv sync --locked --only-group dev
```

Check lint and formatting:

```bash
uv run --locked --only-group dev ruff check .
uv run --locked --only-group dev ruff format --check .
```

Type-check the project, annotation, service, and worker boundaries:

```bash
uv run --locked --only-group dev mypy
```

The checked paths are configured in `pyproject.toml`. Missing third-party stubs are
ignored because parts of the Qt and scientific/model stack do not publish complete
typing metadata; local errors in the configured SqueakPose modules still fail the check.

Apply Ruff's safe lint fixes and formatter locally:

```bash
uv run --locked --only-group dev ruff check --fix .
uv run --locked --only-group dev ruff format .
```

Install and run the same reduced dependency set used by CI:

```bash
uv lock --check
uv sync --locked --only-group test
uv run --locked --only-group test python -m unittest discover -s tests -q
QT_QPA_PLATFORM=offscreen uv run --locked --only-group test \
  python tests/render_ui_screenshots.py --output-dir /tmp/squeakpose-ui
```

The test group explicitly includes OpenCV and PyAV because annotation and video-encoder
tests import them directly; `--only-group test` does not install the application runtime
dependencies implicitly.

Before a release, also exercise the locked application dependency set from a clean
checkout:

```bash
uv lock --check
uv sync --locked
QT_QPA_PLATFORM=offscreen uv run --locked python -m unittest -q tests.test_main_window_lifecycle
```

The lifecycle test creates a temporary project, opens the complete main window
without model weights, closes it, and verifies project-lock cleanup. The UI smoke
renderer constructs the launcher, workflow states, and feature dialogs without
downloading real checkpoints.

On macOS, if the symlink-source test fails only because `/var` and `/private/var`
spell the same temporary directory differently, rerun with a canonical temp path:

```bash
TMPDIR=/private/tmp QT_QPA_PLATFORM=offscreen uv run --locked --only-group test \
  python -m unittest discover -s tests -q
```

Run the PyTorch and Ultralytics environment check:

```bash
uv run --locked python torch_ultralytics_checks.py
```

The environment check reports the selected PyTorch device and verifies that the
core model stack imports successfully.

## Dependency Security

Audit the locked application dependencies without installing them:

```bash
uv audit --locked --no-default-groups
```

The audit command is built into uv and queries the OSV vulnerability database,
so security tooling does not need to be added to the `dev` or GitHub-only
`test` dependency groups. The weekly Supply Chain workflow also validates the
lockfile, audits the Linux/Python 3.14 dependency set, and publishes a
CycloneDX SBOM artifact. Dependabot checks both uv dependencies and pinned
GitHub Actions each week.

Every third-party workflow action is pinned to an
immutable commit revision. Version comments next to workflow action pins keep
the corresponding release visible to reviewers.

## Benchmarking

Datasets for benchmarking in the SqueakPose Studio publication can be found at: 

https://zenodo.org/records/20629815

## Dependency Docs
https://docs.ultralytics.com/help/FAQ#faq

https://pytorch.org/get-started/locally/

https://doc.qt.io/qtforpython-6/

## License

See [`LICENSE`](LICENSE).

The bundled Fira Sans font in `fonts/` is Copyright (c) 2012-2015 The Mozilla
Foundation and Telefonica S.A. and is distributed under the SIL Open Font License 1.1;
see [`fonts/OFL.txt`](fonts/OFL.txt).
