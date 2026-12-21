# Traffic vehicle and number-plate pipeline

This project reads a traffic video and writes `results.csv`, with one row per
tracked vehicle: its vehicle class (`car`, `motorcycle`, `bus`, `truck`), the
aggregated plate OCR text (or blank), and its first-seen timestamp in seconds.

By default, it uses **YOLO11s at `imgsz=960` + ByteTrack** for vehicle
detection/tracking and **FastALPR (`yolo-v9-t-384-license-plate-end2end` +
`cct-s-v2-global-model`)** for plate detection and OCR on filtered vehicle
crops, with confidence-weighted **character-level consensus voting** across
frames. An optional `hyperlpr3` backend can be installed for Chinese plates.

**Status:** quantitatively evaluated on (1) `openalpr/benchmarks` end-to-end
Latin-script plate images (444 images across US, EU, and Brazil: **92.6%** exact
match, **93.2%** exact match given a read, **0.017** CER), and (2) one
300-frame, car-only sequence from the research-only LMV-LP sample (count F1
**0.850**, class accuracy **0.912**). It was also stress-tested and profiled
on a 58.83-second, 2560x1440 fixed-camera Indian traffic clip without manual
labels. See [report.md](report.md) for all numbers, ablations, and failure modes.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pipeline.run --video /path/to/traffic.mp4 --output results.csv
```

By default, the command writes `results.csv` to the current working directory.
See [setup.md](setup.md) for Google Colab (free T4) instructions, all CLI flags,
optional `hyperlpr3` setup, evaluation commands, and privacy notes.

Run the unit tests with:

```bash
python -m pytest -q
```

## Evaluation

1. **Synthetic evaluator sanity check** (included fixtures):

   ```bash
   python -m pipeline.evaluate \
     --predictions tests/fixtures/predictions_synthetic.csv \
     --ground-truth tests/fixtures/ground_truth_synthetic.csv \
     --time-tolerance 0.5
   ```

2. **Real Latin-script plate benchmark** (`openalpr/benchmarks`, 444 US/EU/BR images):

   ```bash
   git clone --depth 1 https://github.com/openalpr/benchmarks.git /tmp/openalpr_benchmarks
   python -m pipeline.eval_plates --dataset-root /tmp/openalpr_benchmarks
   ```

3. **Any manually labeled video**: create a UTF-8 CSV with the same three
   columns (`vehicle_class`, `plate_text`, `first_seen_seconds`) and run
   `python -m pipeline.evaluate --predictions results.csv --ground-truth labels.csv`.

4. **LMV-LP sample sequence benchmark**: see optional steps in [setup.md](setup.md).

## License

Project code is licensed under AGPL-3.0-only. Pretrained weights are downloaded
at runtime from their upstream projects; see [report.md](report.md) for sources
and licenses. No model weights, raw video, or unblurred plate images are
committed to this repository.
