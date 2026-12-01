"""Budowanie łańcucha GStreamer + Intel DL Streamer dla Etapu A."""

from __future__ import annotations

from pathlib import Path

from detection.config import StageAConfig


def pick_h264_encoder(prefer_hw: bool = False) -> tuple[str, str]:
    """Dobiera dostępny enkoder wideo i parser w bieżącym środowisku GStreamera.

    Zwraca parę (element_enkodera, element_parsera_lub_pusty_string).
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    if prefer_hw:
        candidates = [
            ("vah264enc", "vah264enc", "h264parse"),
            ("vaapih264enc", "vaapih264enc", "h264parse"),
            ("x264enc", "x264enc speed-preset=ultrafast tune=zerolatency", "h264parse"),
            ("openh264enc", "openh264enc", "h264parse"),
            ("avenc_mpeg4", "avenc_mpeg4", ""),
        ]
    else:
        candidates = [
            ("x264enc", "x264enc speed-preset=ultrafast tune=zerolatency", "h264parse"),
            ("openh264enc", "openh264enc", "h264parse"),
            ("vah264enc", "vah264enc", "h264parse"),
            ("vaapih264enc", "vaapih264enc", "h264parse"),
            ("avenc_mpeg4", "avenc_mpeg4", ""),
        ]

    for factory_name, element_str, parser_str in candidates:
        if Gst.ElementFactory.find(factory_name) is not None:
            return element_str, parser_str

    tried = [c[0] for c in candidates]
    raise RuntimeError(f"Brak dostępnego enkodera wideo w GStreamerze (sprawdzono: {tried}).")


def build_gvadetect_element(cfg: StageAConfig) -> str:
    """Buduje konfigurację wtyczki gvadetect dla lokalnego modelu OpenVINO IR."""
    vm = cfg.vehicle_model
    backend = vm.pre_process_backend
    if not backend:
        device_upper = vm.device.upper()
        if device_upper == "CPU":
            backend = "opencv"
        elif device_upper == "GPU":
            backend = "va-surface-sharing"
        elif device_upper == "NPU":
            backend = "va"

    parts = [
        f'gvadetect model="{vm.xml.expanduser().resolve()}"',
        f"device={vm.device}",
        f"threshold={vm.threshold}",
        f"nireq={vm.nireq}",
        f"inference-interval={vm.inference_interval}",
    ]
    if backend:
        parts.append(f"pre-process-backend={backend}")
    if vm.labels is not None:
        parts.append(f'labels-file="{vm.labels.expanduser().resolve()}"')
    return " ".join(parts)


def build_stage_a_pipeline(
    cfg: StageAConfig,
    input_mp4: Path,
    output_mp4: Path | None = None,
    display: bool = False,
    benchmark: bool = False,
    encoder_override: tuple[str, str] | None = None,
) -> str:
    """Tworzy kompletny łańcuch potoku Intel DL Streamer dla Etapu A.

    Przepływ:
      filesrc (MP4) -> decodebin3 -> videoconvert (BGRx) -> queue
      -> gvadetect (lokalny OpenVINO IR) -> queue
      -> gvawatermark -> gvafpscounter -> wyjście (MP4 / okno / fakesink)
    """
    input_resolved = input_mp4.expanduser().resolve()
    if not input_resolved.is_file():
        raise FileNotFoundError(f"Nie znaleziono lokalnego pliku wideo: {input_resolved}")

    cfg.vehicle_model.validate_local()
    gvadetect = build_gvadetect_element(cfg)

    core = (
        f'filesrc location="{input_resolved}" ! '
        f"decodebin3 ! "
        f"videoconvert ! video/x-raw,format=BGRx ! "
        f"queue ! "
        f"{gvadetect} ! "
        f"queue ! "
        f"gvawatermark ! "
        f"gvafpscounter"
    )

    if benchmark or (output_mp4 is None and not display):
        return f"{core} ! fakesink sync=false"

    if display and output_mp4 is None:
        return f"{core} ! videoconvert ! autovideosink sync=false"

    assert output_mp4 is not None
    output_resolved = output_mp4.expanduser().resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)

    prefer_hw = cfg.vehicle_model.device.upper() == "GPU"
    encoder, parser = encoder_override or pick_h264_encoder(prefer_hw=prefer_hw)
    parser_segment = f"{parser} ! " if parser else ""

    file_branch = (
        f"queue ! videoconvert ! video/x-raw,format=I420 ! "
        f"{encoder} ! {parser_segment}mp4mux ! "
        f'filesink location="{output_resolved}"'
    )

    if display:
        return (
            f"{core} ! tee name=t "
            f"t. ! {file_branch} "
            f"t. ! queue ! videoconvert ! autovideosink sync=false"
        )

    return f"{core} ! {file_branch}"
