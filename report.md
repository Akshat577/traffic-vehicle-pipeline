# 1. Summary

- Built a pipeline that tracks cars, motorcycles, buses, and trucks and writes one `results.csv` row per vehicle.
- On the 300-frame LMV-LP sample sequence: count precision 0.514, recall 1.000, F1 0.679.
- Plate exact match was 0/30; OCR returned nonempty text for 13/30 matched labeled plates.
- Results are narrow: one car-only sample sequence reconstructed at an assumed 30 FPS.

# 2. Data

Used the `LMV-LP-Sample.zip` sample linked from the
[upstream LSV-LP repository](https://github.com/shawnluxc/LSV-LP) and its
[sample download](https://drive.google.com/file/d/1udqRddpJZMpTdHHQdwZRll6vaYALUiql/view).
The upstream README states the dataset is for academic research only and not
commercial use; it does not provide a standard permissive data license. This
was a noncommercial evaluation. The dataset is not redistributed here.

Only `static2move/336` was used: 300 ordered JPEG frames with per-frame vehicle
IDs, car boxes, plate polygons, and plate strings. The original source video
and timestamps were not in the sample. The evaluation script rebuilt a
temporary MP4 at an assumed 30 FPS and aggregated labels by vehicle ID; all
38 annotated vehicles in this sequence are cars. The frames, labels, temporary
video, and prediction CSV stayed outside GitHub and were not retained in the
repository. No readable plate text or plate image is included in this report.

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

For the dataset benchmark, non-alphanumeric characters were removed while
preserving Unicode letters/digits, and the most frequent label per track was
used as ground truth. Eight vehicles had no usable plate string after
normalization.

# 3. Approach

YOLO11n detects COCO vehicle classes on each frame; ByteTrack supplies temporary
track IDs. Observations sharing an ID are collapsed to one row, with the most
frequent class and earliest timestamp. FastALPR runs every fifth frame by
default. A detected plate is assigned to the smallest vehicle box containing
its center; normalized OCR strings are accumulated and the highest
confidence-sum vote is written. The output is sorted by first-seen time and
written atomically to `results.csv`.

The benchmark script reconstructs the labeled frame sequence as a temporary
video, runs the same pipeline as a user-supplied video, and compares output
rows to one label row per dataset vehicle ID. Evaluation matches events by
first-seen time within a configurable tolerance, then reports count
precision/recall/F1, class accuracy, plate read coverage, and exact plate
match rate. The default matcher is order-preserving; it does not use plate
text to match.

# 4. Results

| What you measured | Result | How many items | On which data |
|---|---:|---:|---|
| Vehicle count precision / recall / F1 | 0.514 / 1.000 / 0.679 | 74 predicted tracks; 38 labeled vehicles; 38 matches | LMV-LP sample, `static2move/336` |
| Vehicle class accuracy | 0.868 (33/38) | 38 time-matched vehicles | Same sequence; all reference labels are car |
| Plate read coverage | 0.433 (13/30) | 30 matched vehicles with usable plate labels | Same sequence |
| Plate exact-match rate | 0.000 (0/30) | 30 matched vehicles with usable plate labels | Same sequence |
| Focused unit tests | 11/11 passed | 11 tests | Synthetic fixtures |

Count metrics use an order-preserving timestamp match with a 0.5-second
tolerance. The 30-plate denominator excludes eight tracks with no usable
normalized reference text. The synthetic evaluator fixtures are also runnable
as documented in `setup.md`; their metrics are a harness check, not model
performance. The benchmark ran on Python 3.12.9, PyTorch 2.7.0, Ultralytics
8.4.240, and FastALPR 0.4.0 on Apple MPS/CoreML; other runtimes may vary.

# 5. Where it fails

On this sample, the pipeline produced 74 tracks for 38 labeled vehicles,
indicating substantial over-counting or ID fragmentation. Despite matching
all 38 labeled events by time, 5/38 matched rows had a non-car class. Plate
OCR was the clearest failure: it read nonempty text for 13 of 30 usable plate
labels, but none matched exactly. Most frame-level plate annotations in this
sequence contain non-ASCII characters; limited script coverage and small,
blurred or oblique plates are plausible causes, but the evaluation did not
isolate them experimentally.

- ByteTrack can lose IDs during occlusion, crowded traffic, abrupt camera
  motion, or long gaps; a lost-and-reacquired vehicle can become two rows.
- This sample labels cars only; it cannot establish accuracy for motorcycles,
  buses, or trucks. Time-only matching can also pair nearby events incorrectly.
- Plate OCR degrades with motion blur, glare, small plates, oblique views,
  occlusion, and plate layouts or scripts unlike the pretrained model's data.
- Timestamp-only evaluation can pair the wrong vehicles when multiple lanes
  have nearly simultaneous entries; it preserves order but has no lane or
  identity labels. Synthetic 30 FPS also means reported times are not source
  timestamps.

# 6. What you cut or did not finish, and why

- No evaluation across all sample sequences, independent locations, or
  non-car classes; the downloadable sample is large and this first pass uses
  one sequence.
- No local plate fine-tuning, plate-format validation, line-crossing counting,
  or manual ID-switch correction; the baseline uses pretrained weights and
  tracker IDs.
- No annotated-video export or web UI; the requested deliverable is the CSV.

# 7. How to reproduce your results (point to your setup.md)

Follow [setup.md](setup.md) to run on a new video, or download the upstream
research-only sample and run `python -m pipeline.benchmark` for the table
metrics. Unit tests are reproduced with `python -m pytest -q`.
