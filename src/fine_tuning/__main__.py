"""Run independently resumable stages of the YOLO11s hard-negative experiment."""

import argparse
import json
from pathlib import Path
import re
import shutil

import yaml


MODULE = Path(__file__).resolve().parent
SRC = MODULE.parent
STAGES = ("fetch", "mine", "prepare", "train", "evaluate")


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=MODULE / "config.yaml")
    parser.add_argument("--sources", type=Path, default=MODULE / "sources.json")
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--resume", action="store_true", help="Resume a saved training checkpoint")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text())
    manifest = json.loads(args.sources.read_text())
    identifiers = [source["id"] for source in manifest]
    if len(set(identifiers)) != len(identifiers) or any(
        not re.fullmatch(r"[a-zA-Z0-9_-]+", identifier) for identifier in identifiers
    ):
        parser.error("Source IDs must be unique and contain only letters, digits, hyphens or underscores.")
    if any(source["split"] not in ("train", "val", "test") or
           Path(source["file"]).name != source["file"] for source in manifest):
        parser.error("Every source needs a valid split and a Commons filename.")
    snapshot = run / "config.json"
    frozen = {"config": cfg, "sources": manifest}
    if snapshot.exists() and json.loads(snapshot.read_text()) != frozen:
        parser.error("Configuration changed. Choose a new run directory.")
    save(snapshot, frozen)

    for stage in STAGES if args.stage == "all" else (args.stage,):
        print(f"== {stage} ==", flush=True)
        if stage == "fetch":
            from .sources import fetch
            save(run / "sources.json", fetch(manifest, args.data.resolve(), run / "media"))
        elif stage == "mine":
            from .mine import load_models, mine_video
            from detection.cnn_verifier import sha256_file
            quality = {}
            videos = {}
            seen_videos = {}
            acquisition = {row["id"]: row for row in json.loads((run / "sources.json").read_text())}
            weights = {key: sha256_file(SRC / cfg[key]) for key in ("baseline", "generic", "cnn", "resnet")}
            provenance = run / "mining_weights.json"
            if provenance.is_file() and json.loads(provenance.read_text()) != weights:
                parser.error("Mining weights changed. Choose a new run directory.")
            save(provenance, weights)
            for source in manifest:
                video = args.data / source["local"] if "local" in source else run / "media" / source["file"]
                if not video.is_file():
                    quality[source["id"]] = {"error": f"Unavailable source: {video}"}
                    continue
                video_hash = sha256_file(video)
                if video_hash in seen_videos:
                    if seen_videos[video_hash] != source["split"]:
                        parser.error(f"Source duplicated across splits: {video}")
                    quality[source["id"]] = {"error": "Duplicate source video"}
                    continue
                seen_videos[video_hash] = source["split"]
                videos[source["id"]] = (video, video_hash)
            baseline, generic, verifiers = load_models(SRC, cfg)
            for source in manifest:
                if source["split"] == "test":
                    continue
                if source["id"] not in videos:
                    continue
                video, video_hash = videos[source["id"]]
                output = run / "mined" / source["id"]
                if (output / "quality.json").is_file():
                    report = json.loads((output / "quality.json").read_text())
                    if report["video_sha256"] != video_hash:
                        parser.error(f"Source changed: {video}. Choose a new run.")
                    quality[source["id"]] = report
                    continue
                partial = output.with_name(output.name + ".partial")
                if partial.exists():
                    shutil.rmtree(partial)
                partial.mkdir(parents=True)
                print(f'Mining {source["id"]}', flush=True)
                attribution = acquisition.get(source["id"], source)
                report = mine_video(video, attribution, partial, cfg, baseline, generic, verifiers)
                report["video_sha256"] = video_hash
                save(partial / "quality.json", report)
                partial.rename(output)
                quality[source["id"]] = report
                print(report, flush=True)
            save(run / "annotation_quality.json", quality)
        else:
            from .experiment import prepare, train, evaluate
            if stage == "prepare":
                prepare(SRC, run, cfg, save)
            elif stage == "train":
                train(SRC, run, cfg, args.resume)
            else:
                evaluate(SRC, run, cfg, manifest, args.data, save)


if __name__ == "__main__":
    main()
