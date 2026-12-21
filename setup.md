# Setup and run

## Output location

By default, the pipeline writes **`results.csv`** to the **current working
directory** (in the Colab steps below, that is
`/content/traffic-vehicle-pipeline/results.csv`). Pass `--output /path/to/file.csv`
to write it somewhere else. The CSV is written atomically and contains exactly
these columns:

`vehicle_class,plate_text,first_seen_seconds`

## Google Colab (free T4 GPU, no Drive mount, no API keys)

1. Open a fresh Colab notebook and select **Runtime → Change runtime type → T4 GPU**.
   (The code falls back cleanly to CPU if CUDA is unavailable.)
2. Clone this repository and install dependencies:

   ```python
   !git clone https://github.com/Akshat577/traffic-vehicle-pipeline.git
   %cd traffic-vehicle-pipeline
   !python -m pip install -q -r requirements.txt
   ```

   *(Optional GPU acceleration for plate OCR/detection: `onnxruntime` in
   `fast-alpr[onnx]` runs on CPU while YOLO11s/ByteTrack runs on the T4 GPU.
   Because tiny crops are skipped and each track stops after 5 accepted reads,
   CPU ONNX is already fast enough for short videos. If you want CUDA ONNX as
   well, swap `fast-alpr[onnx]` for `fast-alpr[onnx-gpu]` in a fresh runtime.)*

3. Upload a video file directly from your computer:

   ```python
   from google.colab import files
   uploaded = files.upload()
   video_path = next(iter(uploaded))
   ```

4. Run the pipeline on the uploaded video:

   ```python
   !python -m pipeline.run --video "$video_path" --output results.csv
   ```

   First run downloads `yolo11s.pt`, `yolo-v9-t-384-license-plates-end2end.onnx`,
   and `cct_s_v2_global.onnx` automatically (internet access required; no API
   keys needed). Progress is printed every 10 seconds.

5. Download the output file:

   ```python
   files.download("results.csv")
   ```

Expected runtime: on a 58.83-second, 2560x1440 dense traffic video (1,765 frames),
the default configuration ran at **8.7 FPS (202.2 s)** on Apple MPS + CPU ONNX;
lower-resolution (1080p) or less dense videos run faster. For a quick smoke test,
pass `--max-seconds 10`.

## Local setup (Python 3.10+)

```bash
git clone https://github.com/Akshat577/traffic-vehicle-pipeline.git
cd traffic-vehicle-pipeline
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pipeline.run --video /path/to/traffic.mp4 --output results.csv
```

### Optional Chinese-plate backend (`hyperlpr3`)

`hyperlpr3` is intentionally **not** in `requirements.txt` because it pulls in
non-headless `opencv-python` and web-server packages (`fastapi`, `uvicorn`)
that are unnecessary for Latin-script traffic and risk dependency conflicts in
fresh Colab environments. To reproduce the LMV-LP Chinese-plate benchmark:

```bash
python -m pip install hyperlpr3==0.1.3
```

## CLI options

```text
python -m pipeline.run --video INPUT [--output results.csv]
                       [--detector-model yolo11s.pt] [--imgsz 960]
                       [--plate-stride 10] [--plate-engine fastalpr|hyperlpr3]
                       [--plate-detector-model yolo-v9-t-384-license-plate-end2end]
                       [--ocr-model cct-s-v2-global-model]
                       [--plate-input vehicle-crops|full-frame]
                       [--min-crop-width 96] [--min-crop-height 72]
                       [--min-plate-conf 0.7] [--min-plate-chars 4]
                       [--max-plate-reads-per-track 5]
                       [--plate-voting consensus|exact]
                       [--min-track-seconds 0.333] [--max-seconds N]
```

- `--detector-model` / `--imgsz`: Ultralytics COCO detector and inference size
  (defaults: `yolo11s.pt`, `960`). On the Pexels clip, raising from
  `yolo11n.pt@640` to `yolo11s.pt@960` raised detected motorcycle tracks from 1
  to 26 and truck tracks from 29 to 73.
- `--plate-stride`: run plate recognition every Nth frame (default: `10`, i.e.
  3x/second at 30 FPS). Vehicle tracking still runs on every frame.
- `--plate-detector-model` / `--ocr-model`: FastALPR ONNX models (defaults:
  `yolo-v9-t-384-license-plate-end2end` and `cct-s-v2-global-model`).
- `--min-crop-width` / `--min-crop-height`: skip plate OCR on vehicle crops
  smaller than 96x72 px (distant vehicles rarely yield readable plates). Set to
  `0` to disable.
- `--min-plate-conf` / `--min-plate-chars`: discard OCR reads below mean
  confidence `0.7` or shorter than `4` alphanumeric characters.
- `--max-plate-reads-per-track`: stop querying plate OCR for a track once it
  accumulates 5 accepted reads (`0` disables early stopping).
- `--plate-voting`: `consensus` (default) chooses the confidence-weighted modal
  string length and votes per character position across frames; `exact` votes
  over whole normalized strings.
- `--min-track-seconds`: discard tracks seen for fewer than `ceil(fps * value)`
  frames (default: `1/3` second = 10 frames at 30 FPS). Use `0` to disable.
- `--plate-engine`: `fastalpr` (default, Latin-script) or `hyperlpr3` (optional
  Chinese-plate backend).

## Unit tests

```bash
python -m pytest -q
```

## Reproducing every evaluation in `report.md`

### 1. Synthetic evaluator sanity check

```bash
python -m pipeline.evaluate \
  --predictions tests/fixtures/predictions_synthetic.csv \
  --ground-truth tests/fixtures/ground_truth_synthetic.csv \
  --time-tolerance 0.5
```

### 2. Real Latin-script plate benchmark (`openalpr/benchmarks`, 444 US/EU/BR images)

```bash
git clone --depth 1 https://github.com/openalpr/benchmarks.git /tmp/openalpr_benchmarks

# Upgraded default config (t-384 + cct-s-v2, conf >= 0.7, len >= 4)
python -m pipeline.eval_plates \
  --dataset-root /tmp/openalpr_benchmarks \
  --ocr-model cct-s-v2-global-model \
  --min-plate-conf 0.7 \
  --min-plate-chars 4 \
  --ocr-device cpu

# Previous baseline config (t-384 + cct-xs-v2, unfiltered)
python -m pipeline.eval_plates \
  --dataset-root /tmp/openalpr_benchmarks \
  --ocr-model cct-xs-v2-global-model \
  --min-plate-conf 0.0 \
  --min-plate-chars 1 \
  --ocr-device cpu
```

The script prints aggregate JSON metrics only (no images or plate strings).

### 3. LMV-LP sample sequence benchmark (Chinese, car-only)

The upstream sample is ~369 MB and states it is for academic research only.
Install optional `hyperlpr3` first (`python -m pip install hyperlpr3==0.1.3`),
then download and extract `static2move/336`:

```python
!python -m pip install gdown
!gdown "https://drive.google.com/uc?id=1udqRddpJZMpTdHHQdwZRll6vaYALUiql" \
  -O /content/LMV-LP-Sample.zip
!unzip -q /content/LMV-LP-Sample.zip \
  "LMV-LP-Sample/videos/static2move/336/*" \
  "LMV-LP-Sample/jsons/static2move/336/*" \
  -d /content/lmv-lp
```

Run the earlier baseline configuration:

```bash
python -m pipeline.benchmark \
  --dataset-root /content/lmv-lp/LMV-LP-Sample \
  --sequence static2move/336 \
  --fps 30 \
  --detector-model yolo11n.pt \
  --imgsz 640 \
  --plate-stride 5 \
  --time-tolerance 0.5 \
  --plate-engine hyperlpr3 \
  --plate-input vehicle-crops \
  --min-plate-conf 0.0 \
  --min-plate-chars 1
```

### 4. Indian fixed-camera traffic stress run (Pexels, unlabeled)

Source: “Bustling Urban Traffic on a Sunny Day”
(https://www.pexels.com/video/bustling-urban-traffic-on-a-sunny-day-31046750/,
[Pexels License](https://www.pexels.com/license/)). Keep all downloaded footage
and generated CSVs private:

```bash
curl -L \
  'https://videos.pexels.com/video-files/31046750/13269669_2560_1440_30fps.mp4' \
  -o /tmp/pexels-indian-traffic.mp4

python -m pipeline.run \
  --video /tmp/pexels-indian-traffic.mp4 \
  --output /tmp/pexels-final.csv
```

### 5. Evaluating your own labeled video

Prepare a UTF-8 CSV with columns `vehicle_class,plate_text,first_seen_seconds`
and run:

```bash
python -m pipeline.evaluate \
  --predictions results.csv \
  --ground-truth labels.csv \
  --time-tolerance 1.0
```

## Privacy and data handling

Do not commit raw traffic footage, unblurred plate images, or CSV outputs
containing plate text to a public repository. Keep downloaded datasets and
generated `results.csv` files local or in non-public storage, and blur plate
regions in any stills included in reports.
