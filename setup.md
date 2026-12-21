# Setup and run

## Google Colab (free T4)

1. Start a new Colab notebook and, if available, choose **Runtime → Change
   runtime type → T4 GPU**. The code falls back to CPU if CUDA is unavailable.
2. Clone this public repository and install dependencies:

   ```python
   !git clone https://github.com/Akshat577/traffic-vehicle-pipeline.git
   %cd traffic-vehicle-pipeline
   !python -m pip install -r requirements.txt
   ```

3. Upload a video from your computer (no Drive mount or API key is needed):

   ```python
   from google.colab import files
   uploaded = files.upload()
   video_path = next(iter(uploaded))
   ```

4. Run the pipeline:

   ```python
   !python -m pipeline.run --video "$video_path" --output results.csv
   ```

   The one required output file is `results.csv` in the repository's current
   working directory (the Colab notebook's `/content/traffic-vehicle-pipeline`
   directory in the commands above). Download it with:

   ```python
   files.download("results.csv")
   ```

The first run downloads YOLO11n and the selected plate-recognition model
weights. FastALPR is the default; `--plate-engine hyperlpr3` selects the
Chinese-plate backend. Keep internet access enabled while installing and
during first inference. There are no credentials or mounted storage
requirements.

## Local setup

Use Python 3.10 or newer:

```bash
git clone https://github.com/Akshat577/traffic-vehicle-pipeline.git
cd traffic-vehicle-pipeline
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pipeline.run --video /path/to/traffic.mp4 --output results.csv
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Options

```text
python -m pipeline.run --video INPUT [--output results.csv]
                       [--plate-stride 5] [--plate-engine fastalpr|hyperlpr3]
                       [--plate-input vehicle-crops|full-frame]
                       [--min-track-seconds 0.333] [--max-seconds N]
```

- `--output`: destination CSV; defaults to `results.csv` in the current
  directory. The CSV has exactly `vehicle_class`, `plate_text`, and
  `first_seen_seconds` columns.
- `--plate-stride`: run plate detection on every Nth frame; defaults to 5.
  Vehicle detection/tracking still runs on every frame.
- `--plate-engine`: defaults to `fastalpr`, intended for general Latin-script
  plates; choose `hyperlpr3` for Chinese plates. The backend does not change
  the rest of the detection, tracking, or aggregation pipeline.
- `--plate-input`: defaults to `vehicle-crops`, running the plate recognizer
  once per detected vehicle crop; choose `full-frame` for the whole image.
  Crop boxes are clipped to image bounds, and detected plate coordinates are
  translated back to full-frame coordinates before association.
- `--min-track-seconds`: discard tracks seen in fewer frames than this duration
  (default: one third of a second). At 30 FPS this requires 10 tracked frames.
  Use `0` to disable the filter. Short legitimate appearances can be dropped.
- `--max-seconds`: optional cap useful for a quick smoke test.

The vehicle classes use COCO IDs for car, motorcycle, bus, and truck.
ByteTrack IDs define a unique vehicle; if tracking loses and later reacquires a
vehicle, it can be counted more than once. The plate text is the confidence-
weighted vote across recognized frames, and is blank if no plate is read.

## Tests and evaluation

Run tests:

```bash
python -m pytest -q
```

To evaluate a new labeled video, prepare a UTF-8 CSV with the exact output
columns and one manually labeled row per vehicle, then run:

```bash
python -m pipeline.evaluate \
  --predictions results.csv \
  --ground-truth labels.csv \
  --time-tolerance 1.0
```

The report's synthetic evaluator sanity check (not model accuracy) is
reproducible with:

```bash
python -m pipeline.evaluate \
  --predictions tests/fixtures/predictions_synthetic.csv \
  --ground-truth tests/fixtures/ground_truth_synthetic.csv \
  --time-tolerance 0.5
```

### Reproduce the LMV-LP sample benchmark

The upstream sample is about 369 MB. Its dataset page says it is for academic
research only and not commercial use; review those terms before downloading.
The images/labels and outputs contain readable plate information. Keep them
local, do not commit them, and do not upload benchmark CSVs.

In Colab, download and extract only the sequence used in the report:

```python
!python -m pip install gdown
!gdown "https://drive.google.com/uc?id=1udqRddpJZMpTdHHQdwZRll6vaYALUiql" \
  -O /content/LMV-LP-Sample.zip
!unzip -q /content/LMV-LP-Sample.zip \
  "LMV-LP-Sample/videos/static2move/336/*" \
  "LMV-LP-Sample/jsons/static2move/336/*" \
  -d /content/lmv-lp
```

Then run the benchmark from the repository root:

```bash
python -m pipeline.benchmark \
  --dataset-root /content/lmv-lp/LMV-LP-Sample \
  --sequence static2move/336 \
  --fps 30 \
  --plate-stride 5 \
  --time-tolerance 0.5 \
  --plate-engine hyperlpr3 \
  --plate-input vehicle-crops
```

The published sample contains ordered JPEG frames and per-frame JSON labels,
not the original video. The benchmark reconstructs a temporary MP4 at the
specified synthetic FPS, derives one ground-truth row per annotated car ID,
runs inference with the Chinese-plate backend, prints aggregate metrics only,
and deletes its temporary video/CSV. `first_seen_seconds` therefore follows
the assumed 30 FPS cadence, not verified source timestamps. To reproduce the
initial FastALPR comparison, replace `--plate-engine hyperlpr3` with
`--plate-engine fastalpr`. To evaluate another included sequence, change
`--sequence` to `move2move/137` or `move2static/168`.

Vehicles are matched by first-seen time (within the tolerance), without using
class or plate text to make the match. The matcher preserves timestamp order;
this is ambiguous when vehicles enter in parallel lanes at nearly the same
time. Count precision/recall/F1 use matched rows, class accuracy is over
matched rows, and plate exact-match rate is over matched rows whose reference
plate is nonempty. Plate comparison ignores case and non-alphanumeric
characters. A `null` rate means its denominator is empty.

### Reproduce the Indian-traffic qualitative stress run

The report also uses a 58.83-second Pexels clip as a qualitative performance
check, not a labeled accuracy benchmark. It is the “Bustling Urban Traffic on
a Sunny Day” clip at
https://www.pexels.com/video/bustling-urban-traffic-on-a-sunny-day-31046750/
and is covered by the [Pexels License](https://www.pexels.com/license/).
Download the 2560x1440 rendition and keep all output files private because
they may contain readable plate text:

```bash
curl -L \
  'https://videos.pexels.com/video-files/31046750/13269669_2560_1440_30fps.mp4' \
  -o /tmp/pexels-indian-traffic.mp4
python -m pipeline.run \
  --video /tmp/pexels-indian-traffic.mp4 \
  --output /tmp/pexels-crops.csv \
  --plate-engine fastalpr \
  --plate-input vehicle-crops \
  --min-track-seconds 0.3333333333
python -m pipeline.run \
  --video /tmp/pexels-indian-traffic.mp4 \
  --output /tmp/pexels-full-frame.csv \
  --plate-engine fastalpr \
  --plate-input full-frame \
  --min-track-seconds 0.3333333333
```

In the recorded Apple MPS run, these commands emitted 145 and one nonempty
plate rows respectively (364 vehicle rows each). These are raw output counts,
not correct-read counts; no manual labels were created for this clip. Timings
depend on hardware and model providers.

## Privacy and data

Use only footage you are licensed or authorized to process. Plates and the
generated CSV can identify people: keep both private, restrict access, and
delete them when no longer needed. Do not commit footage, readable plate
images, or results containing plate text to a public repository.
