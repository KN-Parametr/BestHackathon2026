# Intel Edge AI Challenge evaluation

Run from the repository root with Docker Compose, the `trainer` and
`dlstreamer` images, the prepared EVdet dataset, the local checkpoints and
FFmpeg tools. The default configuration uses the three held-out project clips
and the already exported comparison profiles.

```bash
python3 src/evaluation/run_evaluation.py --out outputs/hackathon-evaluation-new
```

The runner compares six vehicle detection variants on the same EVdet test
images, measures the active DL Streamer pipeline, scores any reviewed video
labels, and publishes the Markdown, CSV, JSON, and light/dark figures.
Use `--plots-only --out outputs/hackathon-evaluation` to regenerate the charts
and report. Use `--reuse-measurements` to score new labels against saved
predictions and regenerate the report without inference. Config copies can
change model paths, confidence thresholds, profile, measurement clip and
inference targets. The trainer stage defaults to `cuda:0`; `--device cpu`
selects PyTorch CPU inference.

## Ground truth and definitions

Export frames from the **original** clip, with source checksums and frame indices:

```bash
PYTHONPATH=src python3 -m evaluation.annotate_video \
  data/ambulance_clips/dunedin.mp4 outputs/annotation-dunedin
```

Use the template in [annotations](annotations/). Annotate every relevant
vehicle in each scored frame. Use a consistent ID while a vehicle is
visible, bounding boxes in original pixel coordinates, and separate states
for vehicle type and active signaling. Use explicit empty vehicle lists for
reviewed negative frames. Leave ambiguous frames out. Move the reviewed
JSON into `src/evaluation/annotations/`, matching the clip basename.
Add difficult negative clips and their independently reviewed labels before
reporting a representative FPR. Test recordings must be independent of
training and hard-negative mining.

Frame metrics evaluate the emitted `emergency_active` flag. Vehicle metrics
measure whether each annotated vehicle/state pair received a matching alert
at IoU 0.50. Contiguous windows with an unmatched emitted box count as
orphan alert episodes. Missing vehicle boxes disable vehicle scoring.
False alarms per minute count starts of false-positive frame runs divided
by reviewed viewing time. Gaps in reviewed footage break runs.

TTAL uses the elapsed monotonic time from decoded ingress of the human-marked
first visible flash frame to egress of the first matching active alert in the
paced trace. The PTS-based offset is also saved for diagnosis. Alerts already
active at the first flash, missed alerts, left-censored onsets and events
without a timing trace are reported separately. A paced trace is currently
collected for the configured benchmark clip. The other clips can contribute
classification metrics, with TTAL unavailable until a trace is collected.
Paced frame processing delay remains separate from TTAL.

## Team hardware measurements

Use a separate output directory and a config with the intended
`pipeline_device` on each machine. Copy the resulting
`benchmark/benchmark.json` into `external-benchmarks/` under the report
directory using a distinct filename, then regenerate the report. Imported
results retain hardware, settings and individual trials. The report lists them
separately. Compare runs using the same profile, clip, score and output sink.

The first run is available locally at
[`outputs/hackathon-evaluation/REPORT.md`](../../outputs/hackathon-evaluation/REPORT.md).
