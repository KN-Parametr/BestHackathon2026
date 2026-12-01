"""Konfiguracja i walidacja lokalnych modeli OpenVINO IR dla Etapu A."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
