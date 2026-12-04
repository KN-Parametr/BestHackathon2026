"""Orchestrate the trainer, DL Streamer and report generation from the host."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def compose(service, mounts, entrypoint, args):
    command = ["docker", "compose", "run", "--rm", "-T", "--entrypoint", entrypoint]
    for source, target in mounts:
        command += ["-v", f"{source}:{target}"]
    subprocess.run([*command, service, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"src/evaluation/configs/hackathon.json")
    parser.add_argument("--annotations", type=Path, default=ROOT/"src/evaluation/annotations")
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/hackathon-evaluation")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device for model comparison")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plots-only", action="store_true", help="Regenerate charts and report from models.json and pipeline.json")
    mode.add_argument("--reuse-measurements", action="store_true", help="Score updated human annotations without inference")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = args.config.resolve()
    root_mount = (output, "/evaluation-out")
    config_mount = (config, "/evaluation-config.json:ro")
    if not (args.reuse_measurements or args.plots_only):
        if (output/"models.json").exists() or (output/"benchmark/benchmark.json").exists():
            parser.error("Measured results are already present. Choose a new --out or regenerate the report.")
        settings = json.loads(config.read_text())
        comparison = ROOT / settings["comparison"]
        compose("trainer", [root_mount, config_mount], "python", [
            "-m", "evaluation.evaluate_models", "--config", "/evaluation-config.json",
            "--out", "/evaluation-out", "--device", args.device,
        ])
        setup = """
if [[ -f /opt/intel/dlstreamer/scripts/setup_dls_env.sh ]]; then
    source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
fi
exec python3 -m evaluation.benchmark --config /evaluation-config.json \
  --comparison /comparison --out /evaluation-out/benchmark
"""
        compose("dlstreamer", [root_mount, config_mount, (comparison, "/comparison:ro")], "bash", ["-ec", setup])
    if not args.plots_only:
        subprocess.run([sys.executable, "-m", "evaluation.evaluate_pipeline", "--root", str(ROOT),
                        "--out", str(output), "--config", str(config), "--annotations", str(args.annotations.resolve())],
                       cwd=ROOT/"src", check=True)
    compose("trainer", [root_mount], "python", ["-m", "evaluation.generate_report", "--out", "/evaluation-out"])
    print(f"Report: {output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
