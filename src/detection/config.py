"""Konfiguracja i walidacja lokalnych modeli OpenVINO IR (Etap A oraz tryb Strobe)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


VALID_TRACKING_TYPES = {
    "zero-term",
    "short-term-imageless",
    "zero-term-imageless",
    "deep-sort",
}
VALID_STAGES = {"a", "classify", "strobe"}
VALID_STROBE_MODES = {"classic", "delta"}


def _parse_scalar(val_str: str) -> Any:
    val_str = val_str.strip()
    if val_str.lower() in ("null", "none", "~", ""):
        return None
    if val_str.lower() == "true":
        return True
    if val_str.lower() == "false":
        return False
    if (val_str.startswith('"') and val_str.endswith('"')) or (
        val_str.startswith("'") and val_str.endswith("'")
    ):
        return val_str[1:-1]
    if val_str.startswith("[") and val_str.endswith("]"):
        inner = val_str[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        return int(val_str)
    except ValueError:
        try:
            return float(val_str)
        except ValueError:
            return val_str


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

        val = _parse_scalar(val_str)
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
    ie_config: str | None = None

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
class TrackerConfig:
    """Parametry wtyczki gvatrack (śledzenie obiektów między klatkami)."""

    tracking_type: str = "zero-term-imageless"

    def validate(self) -> None:
        if self.tracking_type not in VALID_TRACKING_TYPES:
            raise ValueError(
                f"Nieznany tracking_type: {self.tracking_type}. Dozwolone: {sorted(VALID_TRACKING_TYPES)}"
            )


@dataclass
class ClassifierModelConfig:
    """Parametry lokalnego klasyfikatora ROI (gvaclassify: ResNet-18 / VehicleCNN w OpenVINO IR)."""

    enabled: bool = False
    xml: Path | None = None
    model_proc: Path | None = None
    device: str = "CPU"
    object_class: str = "emergency_vehicle"
    nireq: int = 4
    reclassify_interval: int = 3
    threshold: float = 0.50
    positive_label: str = "emergency"
    track_ema_alpha: float = 0.45
    pre_process_backend: str | None = None
    ie_config: str | None = None

    def validate_local(self) -> None:
        if not self.enabled:
            return
        if self.xml is None:
            raise ValueError("classifier.enabled=true wymaga podania ścieżki classifier.xml.")
        xml_path = self.xml.expanduser().resolve()
        if not xml_path.is_file():
            raise FileNotFoundError(
                f"Brak lokalnego pliku klasyfikatora OpenVINO XML: {xml_path}\n"
                "Uruchom: python3 /app/scripts/install_verifier_models.py"
            )
        bin_path = xml_path.with_suffix(".bin")
        if not bin_path.is_file():
            raise FileNotFoundError(
                f"Brak towarzyszącego pliku wag klasyfikatora OpenVINO BIN: {bin_path}"
            )
        if self.model_proc is None:
            raise ValueError("classifier.enabled=true wymaga podania ścieżki classifier.model_proc.")
        proc_path = self.model_proc.expanduser().resolve()
        if not proc_path.is_file():
            raise FileNotFoundError(f"Brak lokalnego pliku model-proc.json: {proc_path}")
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError(
                f"classifier.threshold musi być z przedziału [0, 1], podano: {self.threshold}"
            )
        if self.nireq < 1:
            raise ValueError(f"classifier.nireq musi być >= 1, podano: {self.nireq}")
        if self.reclassify_interval < 0:
            raise ValueError(
                f"classifier.reclassify_interval musi być >= 0, podano: {self.reclassify_interval}"
            )


@dataclass
class StrobeRuntimeConfig:
    """Parametry uruchomieniowe detektora migających świateł (Δ-power / HSV + FFT) w gvapython."""

    mode: str = "delta"
    enable_white_flash: bool = False
    analyze_classes: list[str] = field(default_factory=lambda: ["emergency_vehicle"])
    emergency_classes: list[str] = field(default_factory=lambda: ["emergency_vehicle"])
    min_box_px: int = 18
    window_seconds: float = 1.0
    hold_seconds: float = 0.75
    unconfirmed_grace_seconds: float = 2.0
    grace_min_confidence: float = 0.55
    min_strobe_hz: float = 2.2
    max_strobe_hz: float = 12.0
    fast_p2p_thresh: float = 0.30
    fft_band_rms_thresh: float = 0.10
    fft_band_ratio_thresh: float = 0.50
    strict_spec: bool = False
    show_passive: bool = False

    def validate(self) -> None:
        if self.mode.lower() not in VALID_STROBE_MODES:
            raise ValueError(
                f"Nieznany strobe.mode: {self.mode}. Dozwolone: {sorted(VALID_STROBE_MODES)}"
            )
        if self.unconfirmed_grace_seconds < 0.0:
            raise ValueError(
                f"strobe.unconfirmed_grace_seconds musi być >= 0, podano: {self.unconfirmed_grace_seconds}"
            )
        if not (0.0 <= self.grace_min_confidence <= 1.0):
            raise ValueError(
                f"strobe.grace_min_confidence musi być z przedziału [0, 1], podano: {self.grace_min_confidence}"
            )


@dataclass
class ClassMemoryRuntimeConfig:
    """Parametry stabilizacji klas YOLO z modułu yolo_polishing.class_memory."""

    enabled: bool = True
    class_memory_seconds: float = 1.0
    switch_seconds: float = 0.25
    locked_switch_seconds: float = 0.75
    override_seconds: float = 0.20
    emergency_release_seconds: float = 3.0
    switch_confidence: float = 0.80
    track_timeout: float = 0.50
    match_iou: float = 0.30
    hold_box_seconds: float = 0.20


@dataclass
class PipelineConfig:
    """Pełna konfiguracja potoku DL Streamer (wspiera stage='a', 'classify' oraz 'strobe')."""

    vehicle_model: VehicleModelConfig
    stage: str = "a"
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    classifier: ClassifierModelConfig = field(default_factory=ClassifierModelConfig)
    strobe: StrobeRuntimeConfig = field(default_factory=StrobeRuntimeConfig)
    class_memory: ClassMemoryRuntimeConfig = field(default_factory=ClassMemoryRuntimeConfig)

    def validate_local(self, stage_override: str | None = None) -> None:
        stage = (stage_override or self.stage).lower()
        if stage not in VALID_STAGES:
            raise ValueError(f"Nieznany stage: {stage}. Dozwolone: {sorted(VALID_STAGES)}")
        self.vehicle_model.validate_local()
        if stage in ("classify", "strobe"):
            self.tracker.validate()
            if stage == "classify" and not self.classifier.enabled:
                raise ValueError(
                    "Tryb stage='classify' wymaga włączonego klasyfikatora (classifier.enabled=true)."
                )
            self.classifier.validate_local()
            if stage == "strobe":
                self.strobe.validate()


# Alias wstecznej kompatybilności dla kodu i testów Etapu A
StageAConfig = PipelineConfig


def load_config(config_path: Path) -> PipelineConfig:
    """Wczytuje konfigurację potoku z pliku YAML."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {config_path}")

    raw = _load_yaml_file(config_path)
    vm = raw.get("vehicle_model")
    if not isinstance(vm, dict) or not vm.get("xml"):
        raise ValueError(f"Brak sekcji 'vehicle_model.xml' w {config_path}")

    labels_raw = vm.get("labels")
    vehicle_cfg = VehicleModelConfig(
        xml=Path(str(vm["xml"])),
        labels=Path(str(labels_raw)) if labels_raw else None,
        device=str(vm.get("device", "CPU")),
        threshold=float(vm.get("threshold", 0.35)),
        nireq=int(vm.get("nireq", 4)),
        inference_interval=int(vm.get("inference_interval", 1)),
        pre_process_backend=vm.get("pre_process_backend"),
        ie_config=vm.get("ie_config"),
    )

    trk_raw = raw.get("tracker") if isinstance(raw.get("tracker"), dict) else {}
    tracker_cfg = TrackerConfig(
        tracking_type=str(trk_raw.get("tracking_type", "zero-term-imageless"))
    )

    clf_raw = raw.get("classifier") if isinstance(raw.get("classifier"), dict) else {}
    clf_xml_raw = clf_raw.get("xml")
    clf_proc_raw = clf_raw.get("model_proc")
    classifier_cfg = ClassifierModelConfig(
        enabled=bool(clf_raw.get("enabled", False)),
        xml=Path(str(clf_xml_raw)) if clf_xml_raw else None,
        model_proc=Path(str(clf_proc_raw)) if clf_proc_raw else None,
        device=str(clf_raw.get("device", "CPU")),
        object_class=str(clf_raw.get("object_class", "emergency_vehicle")),
        nireq=int(clf_raw.get("nireq", 4)),
        reclassify_interval=int(clf_raw.get("reclassify_interval", 3)),
        threshold=float(clf_raw.get("threshold", 0.50)),
        positive_label=str(clf_raw.get("positive_label", "emergency")),
        track_ema_alpha=float(clf_raw.get("track_ema_alpha", 0.45)),
        pre_process_backend=clf_raw.get("pre_process_backend"),
        ie_config=clf_raw.get("ie_config"),
    )

    st_raw = raw.get("strobe") if isinstance(raw.get("strobe"), dict) else {}
    strobe_cfg = StrobeRuntimeConfig(
        mode=str(st_raw.get("mode", "delta")).lower(),
        enable_white_flash=bool(st_raw.get("enable_white_flash", False)),
        analyze_classes=list(st_raw.get("analyze_classes", ["emergency_vehicle"])),
        emergency_classes=list(st_raw.get("emergency_classes", ["emergency_vehicle"])),
        min_box_px=int(st_raw.get("min_box_px", 18)),
        window_seconds=float(st_raw.get("window_seconds", 1.0)),
        hold_seconds=float(st_raw.get("hold_seconds", 0.75)),
        unconfirmed_grace_seconds=float(st_raw.get("unconfirmed_grace_seconds", 2.0)),
        grace_min_confidence=float(st_raw.get("grace_min_confidence", 0.55)),
        min_strobe_hz=float(st_raw.get("min_strobe_hz", 2.2)),
        max_strobe_hz=float(st_raw.get("max_strobe_hz", 12.0)),
        fast_p2p_thresh=float(st_raw.get("fast_p2p_thresh", 0.30)),
        fft_band_rms_thresh=float(st_raw.get("fft_band_rms_thresh", 0.10)),
        fft_band_ratio_thresh=float(st_raw.get("fft_band_ratio_thresh", 0.50)),
        strict_spec=bool(st_raw.get("strict_spec", False)),
        show_passive=bool(st_raw.get("show_passive", False)),
    )

    cm_raw = raw.get("class_memory") if isinstance(raw.get("class_memory"), dict) else {}
    class_memory_cfg = ClassMemoryRuntimeConfig(
        enabled=bool(cm_raw.get("enabled", True)),
        class_memory_seconds=float(cm_raw.get("class_memory_seconds", 1.0)),
        switch_seconds=float(cm_raw.get("switch_seconds", 0.25)),
        locked_switch_seconds=float(cm_raw.get("locked_switch_seconds", 0.75)),
        override_seconds=float(cm_raw.get("override_seconds", 0.20)),
        emergency_release_seconds=float(cm_raw.get("emergency_release_seconds", 3.0)),
        switch_confidence=float(cm_raw.get("switch_confidence", 0.80)),
        track_timeout=float(cm_raw.get("track_timeout", 0.50)),
        match_iou=float(cm_raw.get("match_iou", 0.30)),
        hold_box_seconds=float(cm_raw.get("hold_box_seconds", 0.20)),
    )

    return PipelineConfig(
        vehicle_model=vehicle_cfg,
        stage=str(raw.get("stage", "a")).lower(),
        tracker=tracker_cfg,
        classifier=classifier_cfg,
        strobe=strobe_cfg,
        class_memory=class_memory_cfg,
    )
