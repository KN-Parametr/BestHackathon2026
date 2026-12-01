"""Konfiguracja i walidacja lokalnych modeli OpenVINO IR dla Etapu A."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from detection.flash import FlashConfig


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Lekki fallback parsera YAML (na wypadek braku PyYAML w obrazie runtime)."""
    root: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        key, _, raw_val = line.strip().partition(":")
        val_str = raw_val.strip()

        if indent == 0 and not val_str:
            current_section = {}
            root[key] = current_section
            continue

        val: Any
        if val_str.lower() in ("null", "none", "~", ""):
            val = None
        elif val_str.lower() == "true":
            val = True
        elif val_str.lower() == "false":
            val = False
        elif (val_str.startswith('"') and val_str.endswith('"')) or (
            val_str.startswith("'") and val_str.endswith("'")
        ):
            val = val_str[1:-1]
        else:
            try:
                val = int(val_str)
            except ValueError:
                try:
                    val = float(val_str)
                except ValueError:
                    val = val_str

        if indent > 0 and current_section is not None:
            current_section[key] = val
        else:
            root[key] = val

    return root


def _load_yaml_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Plik konfiguracyjny {path} musi zawierać mapę klucz-wartość.")
        return data
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)


@dataclass
class VehicleModelConfig:
    """Parametry lokalnego modelu OpenVINO IR dla Modelu 1 (pojazdy)."""

    xml: Path
    labels: Path | None = None
    device: str = "CPU"
    threshold: float = 0.35
    nireq: int = 4
    inference_interval: int = 1
    pre_process_backend: str | None = None
    classes: str | None = None  # comma-separated labels kept as vehicle candidates (None = all)

    def validate_local(self) -> None:
        """Wymusza obecność lokalnych plików modelu (.xml i .bin) na dysku — zero chmury."""
        xml_path = self.xml.expanduser().resolve()
        if not xml_path.is_file():
            raise FileNotFoundError(
                f"Brak lokalnego pliku modelu OpenVINO XML: {xml_path}\n"
                "Wyeksportuj lokalny model placeholder (yolo11s) lub model kolegi (.pt)\n"
                "do OpenVINO IR przy użyciu src/scripts/export_to_openvino.py\n"
                "albo /opt/intel/dlstreamer/scripts/download_models/download_ultralytics_models.py."
            )

        bin_path = xml_path.with_suffix(".bin")
        if not bin_path.is_file():
            raise FileNotFoundError(
                f"Brak towarzyszącego pliku wag OpenVINO BIN: {bin_path}\n"
                "Format OpenVINO IR wymaga pary plików .xml oraz .bin w tym samym katalogu."
            )

        if self.labels is not None:
            labels_path = self.labels.expanduser().resolve()
            if not labels_path.is_file():
                raise FileNotFoundError(f"Brak lokalnego pliku etykiet: {labels_path}")

        if not (0.0 < self.threshold <= 1.0):
            raise ValueError(f"threshold musi być z przedziału (0, 1], podano: {self.threshold}")
        if self.nireq < 1:
            raise ValueError(f"nireq musi być >= 1, podano: {self.nireq}")
        if self.inference_interval < 1:
            raise ValueError(
                f"inference_interval musi być >= 1, podano: {self.inference_interval}"
            )


@dataclass
class StageAConfig:
    """Konfiguracja potoku dla Etapu A (pojedynczy lokalny detektor w DL Streamerze)."""

    vehicle_model: VehicleModelConfig


def load_config(config_path: Path) -> StageAConfig:
    """Wczytuje konfigurację Etapu A z pliku YAML."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {config_path}")

    raw = _load_yaml_file(config_path)
    vm = raw.get("vehicle_model")
    if not isinstance(vm, dict) or not vm.get("xml"):
        raise ValueError(f"Brak sekcji 'vehicle_model.xml' w {config_path}")

    labels_raw = vm.get("labels")
    return StageAConfig(
        vehicle_model=VehicleModelConfig(
            xml=Path(str(vm["xml"])),
            labels=Path(str(labels_raw)) if labels_raw else None,
            device=str(vm.get("device", "CPU")),
            threshold=float(vm.get("threshold", 0.35)),
            nireq=int(vm.get("nireq", 4)),
            inference_interval=int(vm.get("inference_interval", 1)),
            pre_process_backend=vm.get("pre_process_backend"),
        )
    )


# ---------------------------------------------------------------------------------------------
# Two-stage pipeline configuration (YOLO -> gvatrack -> ResNet light classifier -> temporal rule)
# ---------------------------------------------------------------------------------------------

SRC_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PIPELINE_CONFIG = SRC_DIR / "configs" / "pipeline.yaml"
VALID_DEVICES = ("CPU", "GPU", "NPU", "AUTO")
CLASSIFIER_MODES = ("openvino", "gvaclassify")
TRACKING_TYPES = ("zero-term", "short-term-imageless", "zero-term-imageless")


@dataclass
class ClassifierConfig:
    """Stage 2: emergency light-signal classifier on vehicle crops (IR from export_classifier_to_openvino.py)."""

    xml: Path
    mode: str = "openvino"            # "openvino" = crops in Python (exact training preprocessing);
                                      # "gvaclassify" = in-pipeline element (see docs: padding differs)
    labels: Path | None = None
    model_proc: Path | None = None    # only used by mode=gvaclassify
    device: str = "CPU"
    threshold: float = 0.5            # emergency score counted as a positive frame
    nireq: int = 2
    image_size: int = 128             # must equal the IR input size
    margin_px: float = 0.0            # context margin around the box (checkpoint margin_px is 0.0)
    classify_interval: int = 1        # classify every Nth frame per track (scores are reused in between)
    max_crops_per_frame: int = 8      # classify at most this many biggest vehicles per frame


@dataclass
class TrackingConfig:
    type: str = "short-term-imageless"


@dataclass
class TemporalSettings:
    n: int = 3
    m: int = 5
    cooldown_frames: int = 15
    track_ttl_frames: int = 30


@dataclass
class OutputConfig:
    draw_fps: bool = True
    queue_size: int = 4               # appsink max-buffers (bounded, no frame dropping)


@dataclass
class PipelineConfig:
    vehicle_model: VehicleModelConfig
    classifier: ClassifierConfig
    tracking: TrackingConfig
    temporal: TemporalSettings
    output: OutputConfig
    flash: FlashConfig = field(default_factory=FlashConfig)
    source_path: Path | None = None

    def validate(self) -> None:
        self.flash.validate()
        vm, cl = self.vehicle_model, self.classifier
        for name, dev in (("vehicle_model.device", vm.device), ("classifier.device", cl.device)):
            if dev.split(".")[0].upper() not in VALID_DEVICES:
                raise ValueError(f"{name} must be one of {VALID_DEVICES}, got {dev!r}")
        if cl.mode not in CLASSIFIER_MODES:
            raise ValueError(f"classifier.mode must be one of {CLASSIFIER_MODES}, got {cl.mode!r}")
        if self.tracking.type not in TRACKING_TYPES:
            raise ValueError(f"tracking.type must be one of {TRACKING_TYPES}, got {self.tracking.type!r}")
        if not 0.0 < vm.threshold <= 1.0 or not 0.0 <= cl.threshold <= 1.0:
            raise ValueError("vehicle_model.threshold must be in (0, 1], classifier.threshold in [0, 1]")
        if min(vm.nireq, cl.nireq, vm.inference_interval, cl.classify_interval, cl.max_crops_per_frame,
               self.output.queue_size) < 1:
            raise ValueError("nireq, inference_interval, classify_interval, max_crops_per_frame, queue_size must be >= 1")
        if cl.margin_px < 0 or cl.image_size < 8:
            raise ValueError("classifier.margin_px must be >= 0 and image_size >= 8")
        self.temporal_config()  # validates n/m/cooldown

    def temporal_config(self):
        from detection.temporal import TemporalConfig

        t = self.temporal
        cfg = TemporalConfig(
            n=t.n, m=t.m, score_threshold=self.classifier.threshold,
            cooldown_frames=t.cooldown_frames, track_ttl_frames=t.track_ttl_frames,
        )
        cfg.validate()
        return cfg


def _path(value: Any, base: Path) -> Path | None:
    if not value:
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p)


def load_pipeline_config(config_path: Path | str | None = None) -> PipelineConfig:
    """Load the two-stage pipeline YAML. Relative model paths are resolved against ``src/``."""
    path = Path(config_path) if config_path else DEFAULT_PIPELINE_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {path}")
    raw = _load_yaml_file(path)
    vm, cl = raw.get("vehicle_model"), raw.get("classifier")
    if not isinstance(vm, dict) or not vm.get("xml"):
        raise ValueError(f"Missing 'vehicle_model.xml' in {path}")
    if not isinstance(cl, dict) or not cl.get("xml"):
        raise ValueError(f"Missing 'classifier.xml' in {path}")
    tr, tp, out, fl = (raw.get(k) or {} for k in ("tracking", "temporal", "output", "flash"))
    flash_defaults = FlashConfig()
    flash_kwargs = {}
    for f in dataclasses.fields(FlashConfig):
        if f.name in fl:
            value = fl[f.name]
            if f.name == "mode" and isinstance(value, bool):
                value = "gate" if value else "off"  # YAML 1.1 reads a bare off/on as a boolean
            flash_kwargs[f.name] = type(getattr(flash_defaults, f.name))(value)
    unknown = set(fl) - {f.name for f in dataclasses.fields(FlashConfig)}
    if unknown:
        raise ValueError(f"Unknown flash option(s) in {path}: {sorted(unknown)}")

    cfg = PipelineConfig(
        vehicle_model=VehicleModelConfig(
            xml=_path(vm["xml"], SRC_DIR),
            labels=_path(vm.get("labels"), SRC_DIR),
            device=str(vm.get("device", "CPU")),
            threshold=float(vm.get("threshold", 0.35)),
            nireq=int(vm.get("nireq", 4)),
            inference_interval=int(vm.get("inference_interval", 1)),
            pre_process_backend=vm.get("pre_process_backend"),
            classes=(str(vm["classes"]) if vm.get("classes") else None),
        ),
        classifier=ClassifierConfig(
            xml=_path(cl["xml"], SRC_DIR),
            mode=str(cl.get("mode", "openvino")),
            labels=_path(cl.get("labels"), SRC_DIR),
            model_proc=_path(cl.get("model_proc"), SRC_DIR),
            device=str(cl.get("device", "CPU")),
            threshold=float(cl.get("threshold", 0.5)),
            nireq=int(cl.get("nireq", 2)),
            image_size=int(cl.get("image_size", 128)),
            margin_px=float(cl.get("margin_px", 0.0)),
            classify_interval=int(cl.get("classify_interval", 1)),
            max_crops_per_frame=int(cl.get("max_crops_per_frame", 8)),
        ),
        tracking=TrackingConfig(type=str(tr.get("type", "short-term-imageless"))),
        temporal=TemporalSettings(
            n=int(tp.get("n", 3)), m=int(tp.get("m", 5)),
            cooldown_frames=int(tp.get("cooldown_frames", 15)),
            track_ttl_frames=int(tp.get("track_ttl_frames", 30)),
        ),
        output=OutputConfig(
            draw_fps=bool(out.get("draw_fps", True)), queue_size=int(out.get("queue_size", 4)),
        ),
        flash=FlashConfig(**flash_kwargs),
        source_path=path,
    )
    cfg.validate()
    return cfg
