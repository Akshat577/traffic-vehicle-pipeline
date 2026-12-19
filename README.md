# Traffic vehicle and number-plate pipeline

This project reads a traffic video and writes `results.csv`, with one row per
tracked vehicle: its COCO vehicle class, the best plate OCR text (or blank),
and the first-seen timestamp. It uses YOLO11n + ByteTrack for detection/tracking
and FastALPR for plate detection and OCR.

**Status:** the implementation and synthetic/unit-test evaluation harness are
in place. No labeled traffic video has been evaluated yet, so real-world
accuracy is not claimed. See [report.md](report.md) for the current results and
limitations.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pipeline.run --video /path/to/traffic.mp4
```

By default, the command writes `results.csv` to the current working directory.
See [setup.md](setup.md) for Google Colab instructions, options, evaluation,
and data-handling notes.

Run the unit tests with:

```bash
python -m pytest -q
```

## Evaluation

Create a manually labeled CSV using the same three columns as the output and
compare it with a pipeline output:

```bash
python -m pipeline.evaluate \
  --predictions results.csv \
  --ground-truth labels.csv \
  --time-tolerance 1.0
```

The synthetic evaluator check shown in the report is reproducible with the
fixture CSVs under `tests/fixtures/`; it is a harness check, not model accuracy.

Matching is order-preserving and based on first-seen timestamps; see
[setup.md](setup.md) for metric definitions and caveats.

## License

Project code is licensed under AGPL-3.0-only. The runtime downloads pretrained
weights from their upstream projects; see the data and model sources in
[report.md](report.md). No model weights, input video, or plate images are
committed here.
