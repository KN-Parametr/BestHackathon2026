"""Evaluate saved strobe payloads without treating model predictions as labels."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from evaluation.calculate_kpis import distribution, metrics, ratio, score_clip


def video_timestamps(video):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                             "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video)],
                            text=True, capture_output=True, check=True)
    stamps = [float(row["best_effort_timestamp_time"]) for row in json.loads(result.stdout)["frames"]]
    return [t-stamps[0] for t in stamps]


def evaluate(cfg, root, run, annotations):
    compare = root / cfg["comparison"]
    profile = compare / cfg["pipeline_profile"]
    benchmark_file = run/"benchmark/benchmark.json"
    benchmark = json.loads(benchmark_file.read_text()) if benchmark_file.is_file() else None
    all_frames, all_vehicles, ttal, rows = Counter(), Counter(), [], []
    total_time, false_events, frame_clips, vehicle_clips = 0, 0, 0, 0
    for clip in cfg["pipeline_test_clips"]:
        video = root/"data"/clip
        name = video.stem
        metadata = profile/(name+".jsonl")
        timing = None
        if benchmark and clip == benchmark["clip"]:
            timing = json.loads((run/"benchmark/trace.json").read_text())
            metadata = run/"benchmark/paced.jsonl"
        pred = [json.loads(line) for line in metadata.read_text().splitlines()]
        timestamps = [row["pts_ns"]/1e9 for row in timing] if timing else video_timestamps(video)
        if len(timestamps)!=len(pred):
            raise ValueError(f"Frame count mismatch for {clip}: {len(timestamps)} vs {len(pred)}")
        states = [p["emergency_active"] for p in pred]
        source = annotations/(name+".json")
        row = dict(clip=clip, frames=len(pred), emitted_positive_frames=sum(states),
                   lightbar_frames=sum(any("lightbar_box_2d" in v for v in p["vehicles"]) for p in pred),
                   timestamps=timestamps, predictions=states, truth={}, frame_metrics=None,
                   vehicle_metrics=None, reviewed_frames=0, annotation_status="missing")
        if source.is_file():
            ground = json.loads(source.read_text())
            with video.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if ground["source_sha256"] != digest:
                raise ValueError(f"Annotation source checksum mismatch: {video}")
            row.update(score_clip(ground,pred,timestamps,timing))
            row["annotation_status"]="reviewed"
            frame_clips += row["frame_metrics"] is not None
            vehicle_clips += row["vehicle_metrics"] is not None
            for total,key in ((all_frames,"frame_metrics"),(all_vehicles,"vehicle_metrics")):
                if row[key] is not None:
                    total.update({k:row[key][k] for k in ("tp","tn","fp","fn")})
            ttal.extend(dict(event, clip=clip) for event in row["ttal_events"])
            total_time += row["reviewed_seconds"]
            false_events += row["false_alarm_episodes"]
        rows.append(row)
    trace = json.loads((run/"benchmark/trace.json").read_text()) if benchmark else []
    report = dict(profile=cfg["pipeline_profile"], benchmark=benchmark, videos=rows,
                  frame_metrics=metrics(all_frames) if frame_clips else None,
                  vehicle_metrics=metrics(all_vehicles) if vehicle_clips else None,
                  false_alarm_episodes=false_events if frame_clips else None,
                  false_alarms_per_minute=ratio(60*false_events,total_time), reviewed_seconds=total_time,
                  ttal=dict(milliseconds=distribution([e["ttal_ms"] for e in ttal if e["status"]=="measured"]),
                            events=ttal,status_counts=dict(Counter(e["status"] for e in ttal))),
                  measured_frame_processing_ms=distribution([(f["egress_ns"]-f["ingress_ns"])/1e6 for f in trace]))
    (run/"pipeline.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--annotations",type=Path,required=True)
    a=p.parse_args()
    evaluate(json.loads(a.config.read_text()),a.root,a.out,a.annotations)
