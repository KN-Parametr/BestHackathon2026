"""Publish tables and a Markdown technical report from saved measurements."""

import argparse
import csv
import json
from pathlib import Path

from evaluation.generate_plots import generate


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, pattern="{:.3f}"):
    return "Not available" if value is None else pattern.format(value)


def publish(run):
    model_doc=json.loads((run/"models.json").read_text())
    pipeline=json.loads((run/"pipeline.json").read_text())
    models=model_doc["models"]
    columns=("precision","recall","f1","ordinary_fpr","map50","map50_95","fps","mean_inference_ms",
             "parameters","size_mb","tp","fp","fn")
    table(run/"metrics.csv",[dict(model=name, **{k:row[k] for k in columns}) for name,row in models.items()])
    table(run/"per_video_results.csv",[
        {**{k:row[k] for k in ("clip","frames","emitted_positive_frames","lightbar_frames","reviewed_frames","annotation_status")},
         **{f"{unit}_{key}":(row.get(f"{unit}_metrics") or {}).get(key)
            for unit in ("frame","vehicle") for key in ("tp","tn","fp","fn","precision","recall","f1","fpr")},
         "ttal_measured_events":sum(e["status"]=="measured" for e in row.get("ttal_events", [])),
         "ttal_missed_events":sum(e["status"]=="missed" for e in row.get("ttal_events", [])),
         "false_alarms_per_minute":row.get("false_alarms_per_minute")}
        for row in pipeline["videos"]
    ])
    more_hardware=[]
    for file in sorted((run/"external-benchmarks").glob("*.json")):
        data=json.loads(file.read_text())
        if not data.get("hardware") or "settings" not in data or not data.get("trials"):
            raise ValueError(f"{file}: expected hardware, settings and individual trials.")
        more_hardware.append(dict(source=file.name,**data))
    (run/"metrics.json").write_text(json.dumps(dict(detection=model_doc,pipeline=pipeline,
                                                  external_benchmarks=more_hardware),indent=2))
    best=max(models,key=lambda name:models[name]["f1"])
    final=model_doc["settings"]["final_model"]
    config=model_doc["settings"]
    benchmark=pipeline["benchmark"] or {}
    hardware=model_doc["hardware"]
    frame=pipeline["frame_metrics"] or {}
    vehicles=pipeline["vehicle_metrics"] or {}
    ttal=pipeline["ttal"]["milliseconds"]
    lines=[
        "# Intel Edge AI Challenge — technical evaluation", "",
        "## Methods", "",
        f"Detection uses {model_doc['test_images']:,} held-out EVdet images on {hardware['gpu'] or hardware['device']}. "
        f"Exact training, validation and verifier provenance matches were excluded ({model_doc['excluded_images']:,} images). "
        "YOLO11n was trained on four vehicle classes. Its three emergency categories are collapsed before scoring. "
        f"Operating-point results use a YOLO score of {config['confidence']:.2f} and IoU 0.50. "
        f"For the cascades a verifier score of {config['verifier_confidence']:.2f} gates YOLO emergency boxes. "
        "The ROI gate drops rejected candidates. Binary mAP uses 101-point interpolated precision over a score sweep "
        f"starting at {config['candidate_confidence']:.3f}. Ordinary FPR counts ground-truth ordinary boxes matched "
        "to an emergency prediction divided by all ordinary boxes. Model throughput includes image decode, "
        "preprocessing, prediction, postprocessing and applicable ROI verification after an eight-image warm-up.",
        "", f"Model environment — PyTorch {hardware['torch']}, Ultralytics {hardware['ultralytics']}, "
        f"OpenCV {hardware['opencv']}. Mean inference time uses the YOLO inference timer plus applicable ROI verification.",
        "", "## Vehicle detection", "",
        "| Architecture | Precision | Recall | F1 | Ordinary FPR | mAP50 | mAP50–95 | FPS | Inference ms | Parameters | MB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name,row in models.items():
        lines.append(f"| {name} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | "
                     f"{row['ordinary_fpr']:.2%} | {row['map50']:.3f} | {row['map50_95']:.3f} | "
                     f"{row['fps']:.1f} | {row['mean_inference_ms']:.2f} | {row['parameters']:,} | {row['size_mb']:.2f} |")
    lines += ["", f"**Highest detection F1** — {best} ({models[best]['f1']:.3f}). "
              f"The active pipeline configuration under test uses {final} and strobe verification. "
              "A preference for YOLO11s over YOLO11n on active video requires a separate labeled comparison.", "",
              "## Official active-pipeline KPI", "",
              "| Metric | Result |", "| --- | --- |",
              f"| TTAL (P95) | {fmt((ttal or {}).get('p95'), '{:.1f} ms')} |",
              f"| Pipeline throughput | {fmt(benchmark.get('fps'), '{:.2f} FPS')} |",
              f"| Frame Precision / Recall / F1 | {' / '.join(fmt(frame.get(k)) for k in ('precision','recall','f1'))} |",
              f"| Frame FPR | {fmt(frame.get('fpr'), '{:.2%}')} |",
              f"| Frame TP / TN / FP / FN | {' / '.join(fmt(frame.get(k), '{}') for k in ('tp','tn','fp','fn'))} |",
              f"| Vehicle Precision / Recall / F1 | {' / '.join(fmt(vehicles.get(k)) for k in ('precision','recall','f1'))} |",
              f"| Vehicle FPR | {fmt(vehicles.get('fpr'), '{:.2%}')} |",
              f"| Vehicle TP / TN / FP / FN | {' / '.join(fmt(vehicles.get(k), '{}') for k in ('tp','tn','fp','fn'))} |",
              f"| False alarms per annotated minute | {fmt(pipeline['false_alarms_per_minute'], '{:.2f}')} |",
              "", f"Reviewed frames — {sum(row['reviewed_frames'] for row in pipeline['videos'])} "
              f"of {sum(row['frames'] for row in pipeline['videos'])} frames from three held-out video sources.",
              ""]
    if ttal:
        lines += ["TTAL in ms — "+", ".join(f"{key} {value:.1f}" for key,value in ttal.items())+".",""]
    if statuses := pipeline["ttal"]["status_counts"]:
        lines += ["Event statuses — "+", ".join(f"{key} {value}" for key,value in statuses.items())+".",""]
    if benchmark:
        cpu=benchmark["hardware"]["cpu"]
        values=", ".join(f"{t['fps']:.2f}" for t in benchmark["trials"])
        lines += [f"Throughput hardware — {cpu}, OpenVINO {benchmark['hardware']['device']} target. "
                  "One untimed warm-up, followed by complete decoding, tracking, inference, overlay and JSON "
                  f"generation to a non-rendering sink. Individual runs were {values} FPS. "
                  "Startup and shutdown are included. MP4 encoding is excluded.",""]
    if delay := pipeline.get("measured_frame_processing_ms"):
        lines += [f"Paced replay measured {delay['median']:.1f} ms median and {delay['p95']:.1f} ms P95 "
                  "from decoded frame ingress to processed frame egress, including pipeline queueing. "
                  "These frame timings cannot establish alert latency without first-flash annotations.", ""]
    if more_hardware:
        lines += ["## Team throughput runs", "",
                  *[f"- {row['source']} — {row['hardware'].get('cpu', row['hardware'].get('device', 'recorded hardware'))}, "
                    f"{fmt(row.get('fps'),'{:.2f} FPS')}, {len(row['trials'])} trials." for row in more_hardware], ""]
    balanced=models.get("YOLO11s Balanced")
    cascade=models.get("YOLO11s + ResNet18")
    lines+=["## Findings for the jury",""]
    if balanced and cascade:
        lines += [f"- ResNet18 changed YOLO11s F1 from {balanced['f1']:.3f} to {cascade['f1']:.3f} and throughput "
                  f"from {balanced['fps']:.1f} to {cascade['fps']:.1f} image FPS. Its effect on active alerts remains unmeasured."]
    lines += ["- The pipeline can emit a provisional alert inside the 2-second grace window. "
              "An emitted alert and confirmed strobe are distinct observations.",
              "- The measured pipeline ran on AMD CPU. The model comparison ran on NVIDIA CUDA. "
              "No Intel CPU, iGPU or NPU benchmark was available in this run.",
              "- The YOLO checkpoints differ in their training data selection and class setup. Their ranking describes "
              "these trained checkpoints. It cannot isolate the effect of model size alone.",
              "- EVdet boxes identify vehicle type. The video metrics require independently reviewed activation states, "
              "including ordinary traffic and unlit emergency vehicles. The held-out clips were previously viewed during "
              "development, so a new blinded video set is needed for a confirmatory comparison.",
              "", "## Figures", ""]
    for name in ("architecture","accuracy-throughput","pipeline-summary","emergency-timeline"):
        lines.append(f"![{name}](plots/light/{name}.png)")
    lines += ["", "All figures are available in [light](plots/light/) and [dark](plots/dark/) themes as "
              "PNG (300 DPI), SVG and PDF. Training curves are included where logs were readable.",
              "", "[Model metrics](metrics.csv) · [Per-video metrics](per_video_results.csv) · [Full data](metrics.json)", ""]
    (run/"REPORT.md").write_text("\n".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    generate(a.out)
    publish(a.out)
