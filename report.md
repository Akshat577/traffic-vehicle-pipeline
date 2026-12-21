# 1. Summary

- Built a traffic video pipeline (`YOLO11s@960 + ByteTrack` + `FastALPR` with `cct-s-v2-global-model` OCR and character-consensus voting) that writes one `results.csv` row per tracked vehicle (`car`, `motorcycle`, `bus`, `truck`).
- On `openalpr/benchmarks` (444 real US/EU/Brazil images), plate exact-match rose from **0.894** to **0.926** (**0.932** given a read; **0.991** on Brazil), cutting character error rate (CER) from **0.025** to **0.017** (**0.012** given a read).
- On the LMV-LP `static2move/336` video sequence (38 cars, 300 frames at assumed 30 FPS), a 1/3-second track filter lifted vehicle count F1 from **0.679** to **0.850** (precision **0.810**, recall **0.895**, class accuracy **0.912**).
- On an unlabeled 58.83 s fixed-camera Indian clip (2560x1440), upgrading from `yolo11n@640` to `yolo11s@960` raised motorcycle tracks from **1 to 26** and truck tracks from **29 to 73**; crop filtering, `plate_stride=10`, and per-track early stopping raised throughput from **1.8 to 8.7 FPS** (202.2 s on Apple MPS + CPU ONNX).
- 28/28 unit tests pass; key remaining gaps are unlabeled Indian multi-class/plate accuracy, fresh Colab T4 verification, and non-COCO auto-rickshaws.

# 2. Data

Three public sources were used (none of the raw videos, images, or OCR outputs are committed to GitHub; only heavily pixelated/blurred stills appear in `report_images/`):

- **`openalpr/benchmarks` (`endtoend/{us,eu,br}`)** — [GitHub repository](https://github.com/openalpr/benchmarks), AGPL-3.0. 444 single-image vehicle captures with ground-truth Latin-script plate text (`us`: 222, `eu`: 108, `br`: 114). Plates are alphanumeric, 5–8 chars. **How it differs from target video:** static single images (closer framing, no tracking, no vehicle class labels), used specifically to measure end-to-end plate detection + OCR accuracy and calibrate confidence filtering.
- **`LMV-LP-Sample` (`static2move/336`)** — linked from [LSV-LP](https://github.com/shawnluxc/LSV-LP) ([download](https://drive.google.com/file/d/1udqRddpJZMpTdHHQdwZRll6vaYALUiql/view)). Upstream README restricts use to academic research (non-commercial). 300 ordered JPEG frames with per-frame car IDs and plate labels (38 cars; 30–28 usable non-empty plate labels after normalization depending on matched tracks). Because source video/timestamps are absent, the benchmark reconstructs a temporary MP4 at an assumed 30 FPS and deletes it after evaluation. **How it differs from target video:** car-only, Chinese-script plates, reconstructed FPS.
- **Indian fixed-camera traffic clip** — [“Bustling Urban Traffic on a Sunny Day”](https://www.pexels.com/video/bustling-urban-traffic-on-a-sunny-day-31046750/) by aksinfo7 universe on Pexels ([Pexels License](https://www.pexels.com/license/)). 58.83 s, 2560x1440, 30 FPS (1,765 frames). Closest match to a fixed elevated roadside camera with dense mixed traffic (cars, motorcycles/scooters, buses, trucks, and auto-rickshaws), shadows, and two-way flow. Used as a qualitative stress test and profiling run; no manual labels were created, so output counts are **not** accuracy scores.

Pretrained runtime weights (downloaded automatically, not redistributed):

- **Ultralytics YOLO11 (`yolo11s.pt`, baseline `yolo11n.pt`)** — AGPL-3.0 ([Ultralytics](https://github.com/ultralytics/ultralytics)), COCO labels CC BY 4.0.
- **FastALPR** ([ankandrew/fast-alpr](https://github.com/ankandrew/fast-alpr), MIT) using `open-image-models` `yolo-v9-t-384-license-plate-end2end` and `fast-plate-ocr` `cct-s-v2-global-model` (MIT). Check upstream model-card terms before redistribution.
- **Optional `hyperlpr3`** ([HyperLPR](https://github.com/szad670401/HyperLPR), Apache-2.0) — moved out of `requirements.txt` so it does not introduce `opencv-python`/web-package conflicts in Colab; used only for the Chinese LMV-LP benchmark.

# 3. Approach

1. **Detection & tracking:** YOLO11s (`imgsz=960`) detects COCO classes `car`, `motorcycle`, `bus`, `truck` on every frame; ByteTrack assigns temporary track IDs (reset before each video). Each track collapses to one CSV row using majority-vote class and earliest timestamp. Tracks shorter than `1/3` s (`ceil(fps / 3)` frames) are discarded to suppress fragmentation noise.
2. **Fast, crop-based plate recognition:** Every 10th frame (`--plate-stride 10`, 3x/s at 30 FPS), FastALPR runs only on vehicle crops at least `96x72` px whose track has fewer than `5` accepted reads (`--max-plate-reads-per-track 5`). Crop coordinates are translated back to full-frame coordinates; overlapping-crop detections prefer the smallest enclosing vehicle box and otherwise stay bound to the crop's originating track. Reads below mean confidence `0.7` or shorter than `4` characters are dropped.
3. **Why these choices (backed by ablations below):**
   - `yolo11s@960` over `yolo11n@640`: on Indian highway traffic, `yolo11n@640` missed almost all motorcycles (1 track in 58.83 s); `yolo11s@960` caught 26 motorcycle tracks and 73 truck tracks while cutting 20 s carriageway track churn by 12%.
   - `yolo-v9-t-384` + `cct-s-v2-global-model` over `cct-xs-v2` and `yolo-v9-s-608`: on `openalpr/benchmarks`, upgrading OCR to `cct-s-v2` lifted exact match from 89.4% to 92.6% and cut length mismatches from 10 to 1. Unexpectedly, the larger `yolo-v9-s-608` detector scored *lower* (91.0% vs 92.1% under identical conditions) and ran 3.4x slower on CPU Indian crops, so `t-384` remained the default.
   - Explicit ONNX provider selection (`CUDAExecutionProvider` if available, else `CPUExecutionProvider`): avoids a real `CoreMLExecutionProvider` dynamic-shape runtime error observed on zero-detection crops on macOS.
   - Character-position consensus voting (`--plate-voting consensus`): because 29/30 emitted errors on `openalpr/benchmarks` had the exact right length (single-character substitutions), voting per character position among reads of the confidence-weighted modal length recovers plates even when every individual frame has a different single-character typo.
4. **Evaluation harnesses:** `pipeline.evaluate` computes order-preserving timestamp-matched count P/R/F1, class accuracy, per-class recall, plate coverage, exact match (overall and given-read), and CER. `pipeline.eval_plates` evaluates the exact `FastAlprReader` adapter on `openalpr/benchmarks`. `pipeline.benchmark` evaluates LMV-LP sequences.

# 4. Results

| What you measured | Result | How many items | On which data |
|---|---:|---:|---|
| Plate exact match / CER (`t-384 + cct-xs-v2`, old default, unfiltered) | 0.894 / 0.025 | 444 images (443 reads) | `openalpr/benchmarks` (US/EU/BR) |
| Plate exact match / CER (`t-384 + cct-s-v2`, new default, `conf>=0.7`) | **0.926 / 0.017** | 444 images (441 reads) | `openalpr/benchmarks` (US/EU/BR) |
| Plate exact match / CER given a read (new default) | **0.932 / 0.012** | 441 accepted reads | `openalpr/benchmarks` (US/EU/BR) |
| Regional plate exact match (BR / EU / US, new default) | **0.991 / 0.935 / 0.887** | 114 / 108 / 222 images | `openalpr/benchmarks` |
| Vehicle count P / R / F1, no track filter (`yolo11n@640`) | 0.514 / 1.000 / 0.679 | 74 preds; 38 labels; 38 matches | LMV-LP `static2move/336` |
| Vehicle count P / R / F1, 10-frame filter (`yolo11n@640`) | **0.810 / 0.895 / 0.850** | 42 preds; 38 labels; 34 matches | LMV-LP `static2move/336` |
| Vehicle class accuracy, 10-frame filter | 0.912 (31/34) | 34 matched vehicles | LMV-LP `static2move/336` (car-only) |
| HyperLPR3 plate coverage / exact match (full-frame vs crops) | 0.571 / 0.071 vs 0.536 / 0.071 | 28 matched cars w/ labels | LMV-LP `static2move/336` (Chinese) |
| FastALPR baseline plate coverage / exact match (unfiltered) | 0.433 / 0.000 | 30 matched cars w/ labels | LMV-LP `static2move/336` (Chinese) |
| Tracking-only counts (`yolo11n@640` vs `yolo11s@960`, unlabeled) | 361 (1 moto, 29 truck) vs 520 (26 moto, 73 truck) | 1,765 frames (58.83 s) | Pexels Indian clip (no GT labels) |
| End-to-end throughput, unoptimized vs tuned defaults (Apple MPS + CPU ONNX) | 1.8 FPS vs **8.7 FPS** (202.2 s) | 1,765 frames (2560x1440) | Pexels Indian clip |
| Unit tests (`pytest`) | **28/28 passed** | 28 tests | Synthetic fixtures & mocked adapters |

### Key ablations

**Detector + OCR ablation** on `openalpr/benchmarks` (444 images, `CoreML` enabled in initial sweep; `CPUExecutionProvider` in final eval) and 200 foreground Indian crops (`>=80x60` px from `pexels_indian.mp4` center carriageway):

| Config | `openalpr` exact / CER | Indian crops: `len>=6 & conf>=0.6` | CPU time (200 crops) |
|---|---:|---:|---:|
| `yolo-v9-t-384 + cct-xs-v2` (old) | 0.887 / 0.026 | 1 | 4.4 s |
| **`yolo-v9-t-384 + cct-s-v2` (new)** | **0.921 / 0.016** *(0.926 / 0.017 on CPU EP)* | **6** | **7.1 s** |
| `yolo-v9-s-608 + cct-s-v2` | 0.910 / 0.020 | 4 | 23.9 s |
| `yolo-v9-s-608 + mobile-vit-v2` | 0.849 / 0.037 | — | — |

**Confidence-threshold sweep** (`t-384 + cct-s-v2`, `CPUExecutionProvider`, `n=444`): `min_plate_conf=0.7` kept 441/444 (99.3%) reads with zero loss in total exact matches (0.926), cut wrong reads from 32 to 30, and rejected ~84% of low-confidence outputs on distant Indian crops.

**Pexels output note (unlabeled):** the tuned pipeline emitted 33 high-confidence nonempty plates (`>=0.7`, `>=4` chars) out of 520 tracks (down from 145 unfiltered raw outputs earlier). Length distribution was `{4: 12, 5: 7, 6: 1, 7: 4, 8: 6, 9: 3}`; only 9 reached 8–9 chars and 2 started with `MH`, reflecting how small/oblique most plates are in this wide elevated shot. These are output counts, **not** accuracy scores.

# 5. Where it fails

1. **Visually similar Latin characters (`O`/`0`, `8`/`B`, `Q`/`D`):** across all 30 emitted errors on `openalpr/benchmarks` (`conf>=0.7`), 29 were same-length substitutions and 12 (40%) were `O↔0` confusions (`O→0`: 8, `0→O`: 4, `0→Q`: 2, `0→D`: 2, `8→B`: 2). Region-specific format rules (e.g., Indian state/district digit patterns) would resolve many of these.
2. **Chinese-script plates with Latin-focused defaults:** FastALPR scored 0/30 exact on LMV-LP `static2move/336`; even Chinese-specialized HyperLPR3 scored only 2/28 exact because of small/motion-blurred frames and strict exact-match scoring.
3. **Partial/short reads in wide overhead shots:** even at `conf>=0.7`, 19 of 33 emitted plates on the Pexels Indian clip were 4–5 characters long — far shorter than standard 9–10 character Indian plates — because distant or oblique plates lose characters.
4. **Detection & class errors in mixed Indian traffic** (plate areas blurred/pixelated in all stills):

| Frame (before / after) | Observed error and likely cause |
|---|---|
| ![Pexels 36s with yolo11n@640, plates blurred](report_images/example_36s.jpg) ![Pexels 36s with yolo11s@960, plates pixelated](report_images/after_36s.jpg) | At 36 s, `yolo11n@640` misclassified the right-edge **truck** as `bus`; `yolo11s@960` fixed it to `truck`, but auto-rickshaws remain mapped to `car` because COCO has no auto-rickshaw class. |
| ![Pexels 52s with yolo11n@640, plates blurred](report_images/example_52s.jpg) ![Pexels 52s with yolo11s@960, plates pixelated](report_images/after_52s.jpg) | Even `yolo11s@960` misses the foreground rear-view scooter at 52 s (despite raising full-clip motorcycle tracks from 1 to 26) and falsely labels a static median digital signboard as `bus`. |
| ![Pexels 0s with yolo11n@640, plates blurred](report_images/example_00s.jpg) | Overlapping foreground vehicles and deep tree shadow complicate vehicle/plate association. |
| ![Pexels 20s with yolo11n@640, plates blurred](report_images/example_20s.jpg) | Dense parallel lanes and partial occlusions cause ByteTrack ID switches, counting a vehicle twice. |

5. **Tracker & evaluator limits:** ByteTrack has no re-identification across long occlusions; timestamp-only matching in `pipeline.evaluate` can pair nearby vehicles entering in parallel lanes incorrectly.
6. **Unexpected finding (runtime / CoreML EP):** `yolo-v9-t-384` under macOS `CoreMLExecutionProvider` silently threw errors on zero-detection crops (`runtime shape {0}`) and slightly reduced `openalpr/benchmarks` exact match (0.921 vs 0.926 on `CPUExecutionProvider`). Pinning providers explicitly fixed both reliability and accuracy.

# 6. What you cut or did not finish, and why

- **Manual ground-truth labeling of the Pexels Indian clip:** accurately transcribing ~520 tracks across two traffic directions and tiny distant plates was out of scope for the time budget; instead, quantitative plate accuracy was measured on `openalpr/benchmarks` (444 labeled images) and vehicle counting on LMV-LP (38 labeled cars).
- **Fresh Colab T4 end-to-end execution:** no Colab runtime was accessible from this environment; throughput was profiled locally on Apple MPS + CPU ONNX (8.7 FPS on 2560x1440, well within the 20-minute budget for short videos), and `hyperlpr3` was moved out of `requirements.txt` to reduce Colab dependency risk.
- **Country-specific plate regex/post-processing and auto-rickshaw class:** omitted to keep the pipeline general across unknown test-video regions; adding regex rules risks discarding valid foreign/vanity plates.
- **Line-crossing virtual gate, ReID tracking, fine-tuning, and annotated video UI:** out of scope for a CSV-output baseline and 15-hour time target.

# 7. How to reproduce your results (point to your setup.md)

Follow [setup.md](setup.md) for Google Colab (T4) setup, local installation, CLI options, and exact commands to reproduce `python -m pytest -q`, `python -m pipeline.eval_plates` (`openalpr/benchmarks`), `python -m pipeline.benchmark` (LMV-LP sample), and the Pexels Indian traffic stress run.
