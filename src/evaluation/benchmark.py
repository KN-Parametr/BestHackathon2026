"""Benchmark the active-vehicle pipeline and optionally measure paced frame clocks."""

import argparse
import csv
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from detection.builder import build_pipeline
from detection.config import load_config


def clock_probe(path):
    kwargs = json.dumps({"path": str(path)}).replace('"', '\\"')
    return (f'gvapython module="/app/evaluation/frame_clock.py" class=FrameClock '
            f'function=process_frame kwarg="{kwargs}"')


def trial(cfg, config_path, video, folder, name, paced=False):
    meta = folder / f"{name}.jsonl"
    graph = build_pipeline(cfg, video, json_out=meta, config_path=config_path, benchmark=True)
    if paced:
        marker = "video/x-raw,format=BGRx ! queue !"
        if graph.count(marker) != 1 or graph.count(" ! gvafpscounter") != 1:
            raise ValueError("Unexpected strobe graph for latency probes")
        graph = graph.replace(marker, f"video/x-raw,format=BGRx ! identity sync=true ! "
                              f"{clock_probe(folder / 'ingress.csv')} ! queue !", 1)
        graph = graph.replace(" ! gvafpscounter", f" ! {clock_probe(folder / 'egress.csv')} ! gvafpscounter", 1)
    import shlex
    begin = time.perf_counter()
    result = subprocess.run(["gst-launch-1.0", "-e", *shlex.split(graph)], capture_output=True, text=True)
    seconds = time.perf_counter() - begin
    log = result.stdout + "\n" + result.stderr
    (folder / f"{name}.log").write_text(log)
    if result.returncode or re.search(r"Traceback|Python error|ERROR:", log, re.I) or "Got EOS" not in log:
        raise RuntimeError(f"Incomplete pipeline run {name}: {log[-2000:]}")
    rows = [json.loads(line) for line in meta.read_text().splitlines()]
    if not rows:
        raise ValueError("Pipeline emitted no frames.")
    return {"frames": len(rows), "seconds": seconds, "fps": len(rows) / seconds}


def version(command):
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stdout.strip()


def execute(config, output, data_root, comparison):
    settings = json.loads(config.read_text())
    profile = settings["pipeline_profile"]
    video = data_root / settings["benchmark_clip"]
    cfg_file = comparison / profile / "strobe.yaml"
    cfg = load_config(cfg_file)
    manifest = json.loads((comparison / "manifest.json").read_text())
    variant = next(entry for entry in manifest["profiles"] if entry["name"] == profile)
    if variant["grace"] is None:
        raise ValueError(f"{profile} is not a strobe profile.")
    model = comparison / "models" / variant["model"]
    cfg.vehicle_model.xml = model / "model.xml"
    cfg.vehicle_model.labels = model / "labels.txt"
    cfg.vehicle_model.device = settings["pipeline_device"]
    cfg.vehicle_model.threshold = manifest["threshold"]
    cfg.strobe.unconfirmed_grace_seconds = variant["grace"]
    cfg.classifier.enabled = False
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="active-evaluation-") as tmp:
        folder = Path(tmp)
        trial(cfg, cfg_file, video, folder, "warmup")
        runs = [trial(cfg, cfg_file, video, folder, f"trial-{i+1}") for i in range(settings["benchmark_repeats"])]
        trace = trial(cfg, cfg_file, video, folder, "paced", paced=True)
        with (folder / "ingress.csv").open() as stream:
            ingress = {int(pts): int(ns) for pts, ns in csv.reader(stream)}
        with (folder / "egress.csv").open() as stream:
            egress = [(int(pts), int(ns)) for pts, ns in csv.reader(stream)]
        if len(egress) != trace["frames"] or len(ingress) != len(egress) or len({pts for pts, _ in egress}) != len(egress):
            raise ValueError("Frame clocks and emitted JSON differ in length or have duplicate PTS.")
        delays = []
        first_pts = min(ingress)
        for pts, ns in egress:
            if pts not in ingress or ns < ingress[pts]:
                raise ValueError("Invalid relation between input and output clocks.")
            delays.append({"pts_ns": pts-first_pts, "ingress_ns": ingress[pts], "egress_ns": ns})
        (folder / "trace.json").write_text(json.dumps(delays))
        for file in folder.iterdir():
            shutil.copyfile(file, output / file.name)
    cpu = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    report = {
        "clip": settings["benchmark_clip"], "profile": profile, "warmup_runs": 1,
        "hardware": {"cpu": cpu, "device": cfg.vehicle_model.device, "platform": platform.platform(),
                     "gstreamer": version(["gst-launch-1.0", "--version"]),
                     "gvadetect": next((line.strip() for line in version(["gst-inspect-1.0", "gvadetect"]).splitlines()
                                       if line.strip().startswith("Version")), "unavailable")},
        "settings": {"threshold": cfg.vehicle_model.threshold, "grace_seconds": cfg.strobe.unconfirmed_grace_seconds,
                     "nireq": cfg.vehicle_model.nireq, "sink": "fakesink", "paced_trace": True},
        "trials": runs, "fps": sum(r["frames"] for r in runs)/sum(r["seconds"] for r in runs),
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/app/evaluation/configs/hackathon.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--comparison", type=Path, required=True)
    args = parser.parse_args()
    execute(args.config, args.out, args.data, args.comparison)
