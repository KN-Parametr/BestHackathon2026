"""Compare YOLO checkpoints, class memory, box retention and strobe verification."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import subprocess
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    "balanced": "models/trained/yolo11s-q8rlrb9r/weights/best.pt",
    "more-ordinary": "fine_tuning/runs/more-ordinary-screened/training/weights/best.pt",
    "fine-tuned": "fine_tuning/runs/pilot/training/weights/best.pt",
}
CLIPS = [
    "ambulance_clips/dunedin.mp4",
    "ambulance_clips/poznan.mp4",
    "ambulance_clips/edinburgh.mp4",
    "emergency_clips/police-toronto.mp4",
    "emergency_clips/fire-toronto.mp4",
]


@dataclass(frozen=True)
class Profile:
    name: str
    model: str
    memory: bool = False
    release: float = 3.0
    hold: float = 0.0
    grace: float | None = None


PROFILES = (
    Profile("01-balanced", "balanced"),
    Profile("02-more-ordinary", "more-ordinary"),
    Profile("03-fine-tuned", "fine-tuned"),
    Profile("04-balanced-memory", "balanced", True),
    Profile("05-more-ordinary-memory", "more-ordinary", True),
    Profile("06-fine-tuned-memory", "fine-tuned", True),
    Profile("07-more-ordinary-red-8s", "more-ordinary", True, release=8.0, hold=.2),
    Profile("08-more-ordinary-red-8s-hold", "more-ordinary", True, release=8.0, hold=.5),
    Profile("09-more-ordinary-lights-2s", "more-ordinary", True, release=8.0, hold=.5, grace=2.0),
    Profile("10-more-ordinary-lights-8s", "more-ordinary", True, release=8.0, hold=.5, grace=8.0),
    Profile("11-fine-tuned-red-8s", "fine-tuned", True, release=8.0, hold=.2),
    Profile("12-fine-tuned-red-8s-hold", "fine-tuned", True, release=8.0, hold=.5),
    Profile("13-fine-tuned-lights-2s", "fine-tuned", True, release=8.0, hold=.5, grace=2.0),
    Profile("14-fine-tuned-lights-8s", "fine-tuned", True, release=8.0, hold=.5, grace=8.0),
)


def finalized_mp4(path):
    """Check that the muxer finished writing the movie metadata."""
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        end = path.stat().st_size
        while stream.tell() + 8 <= end:
            offset = stream.tell()
            size, kind = struct.unpack(">I4s", stream.read(8))
            if size == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    return False
                size = struct.unpack(">Q", extended)[0]
            elif size == 0:
                size = end - offset
            if size < stream.tell() - offset or offset + size > end:
                return False
            if kind == b"moov":
                return size > 8
            stream.seek(offset + size)
    return False


def docker(service, run, args):
    entry = ["--entrypoint", "python"] if service == "trainer" else ["--entrypoint", "bash"]
    command = ["docker", "compose", "run", "--rm", "-T", "-v", f"{run}:/comparison", *entry, service]
    if service == "trainer":
        return command + args
    return command + ["-ec", '''
if [[ -f /opt/intel/dlstreamer/scripts/setup_dls_env.sh ]]; then
    source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
fi
exec python3 "$@"
''', "bash", *args]


def export_models(folder):
    from optimization.export_openvino import export_variant, ir_size
    from tempfile import TemporaryDirectory
    import shutil

    for name, checkpoint in CHECKPOINTS.items():
        target = folder / name
        if target.exists():
            ir_size(target)
            continue
        path = Path("/app") / checkpoint
        if not path.is_file():
            raise FileNotFoundError(path)
        with TemporaryDirectory(dir=folder) as temp:
            ir, _, _ = export_variant(path, "FP16", Path(temp) / "export", [1, 3, 640, 640],
                                      expected_classes=["other_vehicle", "emergency_vehicle"])
            xml, _ = ir_size(ir)
            xml.rename(ir / "model.xml")
            xml.with_suffix(".bin").rename(ir / "model.bin")
            shutil.move(ir, target)


def process_profile(folder, settings, profile):
    import re

    threshold = str(settings["threshold"])
    failures = []
    target = folder / profile.name
    target.mkdir(exist_ok=True)
    if profile.grace is not None:
        config = Path("/app/configs/stage_strobe.yaml").read_text()
        for key, value in {"emergency_release_seconds": profile.release,
                           "hold_box_seconds": profile.hold, "track_timeout": .8}.items():
            config, count = re.subn(rf"(?m)^(  {key}:).*$", rf"\1 {value}", config)
            if count != 1:
                raise ValueError(f"Expected a single {key} in stage_strobe.yaml")
        (target / "strobe.yaml").write_text(config)
    for clip in settings["clips"]:
        stem = Path(clip).stem
        output = target / f"{stem}.mp4"
        summary_path = target / f"{stem}.lights.json"
        if finalized_mp4(output) and (profile.grace is None or summary_path.is_file()):
            continue
        if not render_clip(folder, profile, target, clip, threshold):
            failures.append(f"{profile.name}/{stem}")
    return failures


def light_counts(meta, profile):
    from dataclasses import asdict

    frames = [json.loads(line)["vehicles"] for line in meta.read_text().splitlines()]
    return {
        "frames": len(frames),
        "frames_with_emergency": sum(bool(vehicles) for vehicles in frames),
        "frames_with_lightbar": sum(any("lightbar_box_2d" in v for v in vehicles) for vehicles in frames),
        "frames_with_vehicle_without_lightbar": sum(any("lightbar_box_2d" not in v for v in vehicles)
                                                    for vehicles in frames),
        "profile": asdict(profile),
    }


def render_clip(folder, profile, target, clip, threshold):
    import shutil
    from tempfile import TemporaryDirectory

    model = folder / "models" / profile.model
    stem = Path(clip).stem
    with TemporaryDirectory(prefix="yolo-comparison-") as directory:
        local = Path(directory)
        video = local / "output.mp4"
        meta = local / "output.jsonl"
        shared = ["--input", f"/data/{clip}", "--model", str(model / "model.xml"),
                  "--threshold", threshold, "--output", str(video)]
        if profile.grace is None:
            args = ["-m", "yolo_polishing.run_video", *shared, "--display-threshold", threshold]
            if profile.memory:
                args += ["--class-memory", "--track-timeout", ".8",
                         "--emergency-release-seconds", str(profile.release), "--hold-box-seconds", str(profile.hold)]
        else:
            args = ["/app/main.py", *shared, "--config", str(target / "strobe.yaml"),
                    "--stage", "strobe", "--classifier", "none", "--labels", str(model / "labels.txt"),
                    "--grace-seconds", str(profile.grace), "--json", str(meta)]
        print(f"{profile.name} / {stem}", flush=True)
        with (target / f"{stem}.log").open("w") as log:
            result = subprocess.run(["python3", *args], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not finalized_mp4(video):
            return False
        if profile.grace is not None:
            counts = light_counts(meta, profile)
            shutil.copyfile(meta, target / f"{stem}.jsonl")
            (target / f"{stem}.lights.json").write_text(json.dumps(counts, indent=2))
        temporary = target / f"{stem}.partial.mp4"
        shutil.copyfile(video, temporary)
        temporary.replace(target / f"{stem}.mp4")
        return True


def process_videos(folder):
    settings = json.loads((folder / "manifest.json").read_text())
    failures = [failure for profile in PROFILES for failure in process_profile(folder, settings, profile)]
    if failures:
        raise RuntimeError("Failed video jobs: " + ", ".join(failures))


def compare(run, clips):
    for profile in PROFILES:
        for clip in clips:
            stem = Path(clip).stem
            current = run / profile.name / f"{stem}.mp4"
            reference = ROOT / "data" / clip if profile == PROFILES[0] else run / PROFILES[0].name / f"{stem}.mp4"
            destination = current.with_name(f"{stem}-comparison.mp4")
            if finalized_mp4(destination) or not (finalized_mp4(current) and finalized_mp4(reference)):
                continue
            temporary = destination.with_suffix(".partial.mp4")
            temporary.unlink(missing_ok=True)
            filters = "[0:v]scale=-2:540,setsar=1[l];[1:v]scale=-2:540,setsar=1[r];[l][r]hstack=inputs=2:shortest=1[v]"
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(reference), "-i", str(current),
                            "-filter_complex", filters, "-map", "[v]", "-an", "-c:v", "libx264",
                            "-preset", "fast", "-crf", "22", "-movflags", "+faststart", str(temporary)], check=True)
            if not finalized_mp4(temporary):
                raise RuntimeError(f"Incomplete comparison: {temporary}")
            temporary.replace(destination)


def summarize_lights(run, clips):
    import csv

    fields = ("profile", "clip", "frames", "frames_with_emergency",
              "frames_with_lightbar", "frames_with_vehicle_without_lightbar")
    with (run / "lights-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for profile in PROFILES:
            if profile.grace is None:
                continue
            for clip in clips:
                stem = Path(clip).stem
                report = run / profile.name / f"{stem}.lights.json"
                metadata = report.with_name(f"{stem}.jsonl")
                if metadata.is_file():
                    counts = light_counts(metadata, profile)
                    report.write_text(json.dumps(counts, indent=2))
                    writer.writerow({"profile": profile.name, "clip": clip,
                                     **{key: counts[key] for key in fields[2:]}})


def main():
    import sys
    from dataclasses import asdict
    import shutil
    import time

    container_folder = Path("/comparison")
    if sys.argv[1:] == ["_export"]:
        (container_folder / "models").mkdir(exist_ok=True)
        export_models(container_folder / "models")
        return
    if sys.argv[1:] == ["_process"]:
        process_videos(container_folder)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="+", default=CLIPS, help="MP4 paths relative to data/")
    parser.add_argument("--threshold", type=float, default=.50, help="Common YOLO confidence threshold")
    parser.add_argument("--resume", type=Path, help="Continue a previous output directory")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if not all(shutil.which(name) for name in ("docker", "ffmpeg")):
        parser.error("Docker Compose and ffmpeg are required on the host.")
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    run = args.resume.resolve() if args.resume else Path(mkdtemp(prefix="mega-porownanie.", dir=outputs))
    print(f"Output directory: {run}", flush=True)
    manifest = run / "manifest.json"
    profiles = [asdict(profile) for profile in PROFILES]
    if args.resume:
        if run.parent != outputs or not manifest.is_file():
            parser.error("--resume must point to a comparison directory under outputs/.")
        previous = json.loads(manifest.read_text())
        if previous["checkpoints"] != CHECKPOINTS or previous["profiles"] != profiles[:len(previous["profiles"])]:
            parser.error("The run's profiles or checkpoint paths changed. Start a new run.")
        args.clips = previous["clips"]
    clips = [Path(clip) for clip in args.clips]
    if any(clip.is_absolute() or ".." in clip.parts or clip.suffix.lower() != ".mp4"
           or not (ROOT / "data" / clip).is_file() for clip in clips):
        parser.error("--clips must list existing MP4 paths relative to data/")
    if len({clip.stem for clip in clips}) != len(clips):
        parser.error("Clip basenames must be unique.")
    threshold = previous["threshold"] if args.resume else args.threshold
    manifest.write_text(json.dumps({"clips": args.clips, "threshold": threshold,
                                    "checkpoints": CHECKPOINTS, "profiles": profiles}, indent=2))
    for profile in PROFILES:
        (run / profile.name).mkdir(exist_ok=True)
    script = ["-m", "scripts.compare_yolo_video"]
    subprocess.run(docker("trainer", run, [*script, "_export"]), cwd=ROOT, check=True)
    processing = subprocess.run(docker("dlstreamer", run, [*script, "_process"]), cwd=ROOT)
    if processing.returncode == 0:
        expected = [run / profile.name / f"{clip.stem}.mp4" for profile in PROFILES for clip in clips]
        deadline = time.monotonic() + 20
        while missing := [path for path in expected if not finalized_mp4(path)]:
            if time.monotonic() >= deadline:
                raise RuntimeError("Incomplete rendered videos: " + ", ".join(str(path) for path in missing))
            time.sleep(.5)
    compare(run, args.clips)
    summarize_lights(run, args.clips)
    processing.check_returncode()
    print(f"Comparison complete: {run}", flush=True)


if __name__ == "__main__":
    main()
