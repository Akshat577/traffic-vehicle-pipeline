# 1. Summary

- Built a video pipeline that tracks cars, motorcycles, buses, and trucks, and votes plate OCR across frames.
- Writes one `results.csv` row per tracker ID, with class, plate text (or blank), and first-seen seconds.
- **Headline real-video accuracy: not measured**; no labeled traffic video has been run in this implementation.
- Eight focused unit tests cover aggregation, association, CSV output, and evaluation behavior.

# 2. Data

No traffic footage or plate images were used for evaluation or committed. The
evaluation harness is ready for an authorized, manually labeled video; until
one is available, this report makes no vehicle-count, class, or OCR accuracy
claim.

At inference, the pipeline uses public pretrained models:

- Ultralytics YOLO11n, pretrained on COCO, downloaded by the `ultralytics`
  package as `yolo11n.pt`. Ultralytics code and weights are offered under
  AGPL-3.0; COCO annotations are CC BY 4.0. Sources:
  [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics),
  [COCO dataset](https://cocodataset.org/#termsofuse).
- FastALPR's default plate detector and OCR model are downloaded at runtime
  through [FastALPR](https://github.com/ankandrew/fast-alpr), which uses
  [open-image-models](https://github.com/ankandrew/open-image-models) for plate
  detection and [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)
  for OCR. These software projects are MIT-licensed. Model files are not
  redistributed here; check the upstream model-card terms before redistributing
  or deploying the downloaded weights.

There was no additional data preparation or annotation in this implementation.

# 3. Approach

YOLO11n detects COCO vehicle classes on each frame; ByteTrack supplies temporary
track IDs. Observations sharing an ID are collapsed to one row, with the most
frequent class and earliest timestamp. FastALPR runs every fifth frame by
default. A detected plate is assigned to the smallest vehicle box containing
its center; normalized OCR strings are accumulated and the highest
confidence-sum vote is written. The output is sorted by first-seen time and
written atomically to `results.csv`.

The separate evaluation script matches predicted and labeled rows by
first-seen time within a configurable tolerance and reports count
precision/recall/F1, class accuracy, and exact plate match rate.

# 4. Results

| What you measured | Result | How many items | On which data |
|---|---:|---:|---|
| Focused unit tests | 8/8 passed | 8 tests | Synthetic fixtures |
| Evaluator sanity check | Count F1 1.00; class accuracy 1.00; plate exact-match 0.50 | 2 vehicles; 2 reference plate strings | Synthetic CSV fixtures, not model output |
| Vehicle count precision / recall / F1 | Not measured | 0 labeled vehicles | No traffic video run |
| Vehicle class accuracy | Not measured | 0 matched vehicles | No traffic video run |
| Plate exact-match rate | Not measured | 0 labeled plates | No traffic video run |

The evaluator sanity check verifies CSV matching and metric calculations; the
synthetic strings are not real plates. Tests and that fixture run verify
implementation behavior, not model accuracy or end-to-end video runtime. No
real-video accuracy numbers are available yet.

# 5. Where it fails

No real-video examples have been evaluated, so observed failure cases are not
available yet. Expected failure modes are:

- ByteTrack can lose IDs during occlusion, crowded traffic, abrupt camera
  motion, or long gaps; a lost-and-reacquired vehicle can become two rows.
- COCO classes and viewpoints may not match the target camera or local vehicle
  taxonomy; small, distant, or partially hidden vehicles can be missed or
  misclassified.
- Plate OCR degrades with motion blur, glare, small plates, oblique views,
  occlusion, and plate layouts or scripts unlike the pretrained model's data.
- Timestamp-only evaluation can pair the wrong vehicles when multiple lanes
  have nearly simultaneous entries; it preserves order but has no lane or
  identity labels.

# 6. What you cut or did not finish, and why

- No licensed labeled traffic clip was selected or annotated, so no honest
  empirical accuracy claim or failure-example gallery is included.
- No local-country plate fine-tuning, plate-format validation, line-crossing
  counting, or manual ID-switch correction; the baseline uses pretrained
  weights and tracker IDs to keep this first implementation small.
- No annotated-video export or web UI; the requested deliverable is the CSV.

# 7. How to reproduce your results (point to your setup.md)

Follow [setup.md](setup.md) to install and run in a fresh Google Colab session.
The eight test results can be reproduced with `python -m pytest -q`. Real-video
metrics require an authorized video plus a manually labeled CSV and are
reproduced with the evaluation command in `setup.md`.
