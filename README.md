# Traffic vehicle and number-plate pipeline

This project reads a traffic video and writes `results.csv`, with one row per
tracked vehicle: its COCO vehicle class, the best plate OCR text (or blank),
and the first-seen timestamp. It uses YOLO11n + ByteTrack for detection/tracking
and FastALPR for plate detection and OCR by default. HyperLPR3 can be selected
for Chinese plates.

**Status:** the pipeline has been quantitatively evaluated on one 300-frame,
car-only sequence from the research-only LMV-LP sample and run qualitatively
on a separate Indian traffic clip without ground-truth labels. Results and
limitations are in [report.md](report.md); these are narrow tests, not broad
real-world accuracy claims.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pipeline.run --video /path/to/traffic.mp4
```

By default, the command writes `results.csv` to the current working directory.
See [setup.md](setup.md) for Google Colab instructions, options, evaluation,
and data-handling notes.

Select the Chinese-plate OCR backend with `--plate-engine hyperlpr3`; the
default `fastalpr` backend is intended for general Latin-script plates.
By default, tracks shorter than one third of a second are filtered to reduce
fragmentation noise; adjust this with `--min-track-seconds`.
Plate recognition runs on detected vehicle crops by default. Use
`--plate-input full-frame` to compare with whole-frame inference.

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

The evaluation script can also run the included synthetic evaluator check:

```bash
python -m pipeline.evaluate \
  --predictions tests/fixtures/predictions_synthetic.csv \
  --ground-truth tests/fixtures/ground_truth_synthetic.csv \
  --time-tolerance 0.5
```

For the reported LMV-LP benchmark, follow the optional dataset steps in
[setup.md](setup.md). The dataset is not included in the repository.

Matching is order-preserving and based on first-seen timestamps; see
[setup.md](setup.md) for metric definitions and caveats.

## License

Project code is licensed under AGPL-3.0-only. The runtime downloads pretrained
weights from their upstream projects; see the data and model sources in
[report.md](report.md). No model weights, input video, or plate images are
committed here.
