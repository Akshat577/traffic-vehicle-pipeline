# 1. Summary

- Built a pipeline that tracks cars, motorcycles, buses, and trucks and writes one `results.csv` row per vehicle.
- With a one-third-second track filter: count precision 0.810, recall 0.895, F1 0.850; class accuracy 0.912.
- On the same sample without filtering, count F1 was 0.679. On a separate Indian clip, crop inference produced 145 nonempty plate reads versus one with full-frame input (not accuracy).
- Results are narrow: one car-only sequence reconstructed at an assumed 30 FPS; these results do not establish performance on other classes or locations.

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
- HyperLPR3 is an optional Chinese-plate recognizer from
  [its upstream repository](https://github.com/szad670401/HyperLPR), whose
  package metadata states Apache License 2.0. The benchmark uses it because the
  sample is Chinese; FastALPR remains the default for general Latin-script
  traffic. Check upstream for terms on downloaded model artifacts.

For a qualitative stress run, I also used the 58.83-second, 2560x1440
[“Bustling Urban Traffic on a Sunny Day” Pexels clip](https://www.pexels.com/video/bustling-urban-traffic-on-a-sunny-day-31046750/)
by aksinfo7 universe. Its page describes a wide shot of traffic in India; it
is available under the [Pexels License](https://www.pexels.com/license/), which
allows free use and adaptation subject to its restrictions. Four report stills
are included with plate areas blurred. The clip and any OCR output were not
committed.

For the dataset benchmark, non-alphanumeric characters were removed while
preserving Unicode letters/digits, and the most frequent label per track was
used as ground truth. Eight vehicles had no usable plate string after
normalization.

# 3. Approach

YOLO11n detects COCO vehicle classes on each frame; ByteTrack supplies temporary
track IDs. Observations sharing an ID are collapsed to one row, with the most
frequent class and earliest timestamp. Tracks with fewer than 10 observed
frames at 30 FPS are discarded by default; `--min-track-seconds` scales the
threshold with the input video FPS. FastALPR runs on each vehicle crop every
fifth frame by default; HyperLPR3 can be selected for Chinese plates. Crop
detections are translated back to full-frame coordinates and assigned to the
smallest containing vehicle. Normalized OCR strings are accumulated and the
highest confidence-sum vote is written. The output is sorted by first-seen
time and written atomically to `results.csv`.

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
| Vehicle count precision / recall / F1, no track filter | 0.514 / 1.000 / 0.679 | 74 predicted tracks; 38 labeled vehicles; 38 matches | LMV-LP sample, `static2move/336`; HyperLPR3 |
| Vehicle count precision / recall / F1, 10-frame filter | 0.810 / 0.895 / 0.850 | 42 predicted tracks; 38 labels; 34 matches | Same sequence; minimum duration 0.333 s |
| Vehicle class accuracy, 10-frame filter | 0.912 (31/34) | 34 time-matched vehicles | Same sequence; all reference labels are car |
| HyperLPR3 plate read coverage / exact match, full frame | 0.571 (16/28) / 0.071 (2/28) | 28 matched vehicles with usable plate labels | Same sequence; 10-frame filter |
| HyperLPR3 plate read coverage / exact match, vehicle crops | 0.536 (15/28) / 0.071 (2/28) | 28 matched vehicles with usable plate labels | Same sequence; 10-frame filter |
| FastALPR baseline plate read coverage / exact match, unfiltered | 0.433 (13/30) / 0.000 (0/30) | 30 matched vehicles with usable plate labels | Same sequence; earlier baseline |
| FastALPR nonempty plate rows, Pexels full-frame vs crops | 1/364 vs 145/364 | 364 predicted tracks per run | 58.83-second Pexels Indian traffic clip; labels unavailable |
| Local run time, full-frame vs crops | 83.57 s vs 125.44 s | One 58.83-second clip | Apple MPS; not a Colab T4 measurement |
| Focused tests | 20/20 passed | 20 tests | Synthetic fixtures and mocked adapters |

Count metrics use an order-preserving timestamp match with a 0.5-second
tolerance. The denominator for plate metrics excludes matched vehicles with
no usable reference text. Filtering raised count F1 in this sequence but
reduced matched-vehicle recall from 38/38 to 34/38. The initial FastALPR baseline
had zero exact plate matches. The synthetic evaluator
fixtures are also runnable as documented in `setup.md`; their metrics are a
harness check, not model performance. The HyperLPR3 benchmark ran on Python
3.12.9 and Ultralytics 8.4.240 on Apple MPS; other runtimes may vary.
The Pexels figures are inference-output counts only: the clip has no labels,
so 145 reads must not be interpreted as correct plates.

# 5. Where it fails

Without filtering, this sample produced 74 tracks for 38 labels. The one-third-
second threshold reduced this to 42 tracks, with 34/38 reference vehicles
matched; short true tracks may be discarded alongside fragmented false tracks.
Plate OCR remains weak even with the Chinese-specific backend: after filtering,
it read text for 16 of 28 matched vehicles with usable labels, but only two
matched exactly. Vehicle crops did not improve this sample: read coverage
fell slightly (16/28 to 15/28), while exact matches were unchanged (2/28).
This Chinese-script sample does not establish whether crops help on Indian
plates. Choosing a backend for the plate script alone does not solve
recognition errors or track-level aggregation.

The Pexels clip contains dense mixed traffic, shadows, distant vehicles, and
partial edge views. The ID overlays below illustrate observed failure
conditions; they are qualitative examples, not human-verified accuracy labels.

| Frame | Observed condition and likely cause |
|---|---|
| ![Pexels traffic at 0 seconds, plate areas blurred](report_images/example_00s.jpg) | Overlapping foreground boxes and deep tree shadow make vehicle/plate association ambiguous. |
| ![Pexels traffic at 20 seconds, plate areas blurred](report_images/example_20s.jpg) | Dense parallel lanes and partial occlusions increase ID switches and cross-vehicle plate association. |
| ![Pexels traffic at 36 seconds, plate areas blurred](report_images/example_36s.jpg) | A truck enters at the right image boundary; truncation can shorten its track and clip its plate crop. |
| ![Pexels traffic at 52 seconds, plate areas blurred](report_images/example_52s.jpg) | A small scooter is visible near the lower edge without a vehicle box; small scale and boundary position contribute to missed detections. |

- ByteTrack can lose IDs during occlusion, crowded traffic, abrupt camera
  motion, or long gaps; a lost-and-reacquired vehicle can become two rows.
- This sample labels cars only; it cannot establish accuracy for motorcycles,
  buses, or trucks. Time-only matching can also pair nearby events incorrectly.
- COCO has no auto-rickshaw class. Auto-rickshaws therefore have no dedicated
  output class and may be mapped to another vehicle category.
- Plate OCR degrades with motion blur, glare, small plates, oblique views,
  occlusion, and plate layouts or scripts unlike the pretrained model's data.
- Timestamp-only evaluation can pair the wrong vehicles when multiple lanes
  have nearly simultaneous entries; it preserves order but has no lane or
  identity labels. Synthetic 30 FPS also means reported times are not source
  timestamps.

# 6. What you cut or did not finish, and why

- No evaluation across all sample sequences, independent locations, or
  non-car classes; this run covers one sequence only.
- The Indian Pexels clip was run as a qualitative stress test but was not
  manually labeled, so it has no accuracy score. A fresh Colab T4 run was not
  available in this environment; the reported timing is local Apple MPS only.
- No local plate fine-tuning, plate-format validation, line-crossing counting,
  or manual ID-switch correction; the baseline uses pretrained weights and
  tracker IDs.
- No annotated-video export or web UI; the requested deliverable is the CSV.

# 7. How to reproduce your results (point to your setup.md)

Follow [setup.md](setup.md) to run on a new video, or download the upstream
research-only sample and run `python -m pipeline.benchmark` for the table
metrics. Unit tests are reproduced with `python -m pytest -q`.
