"""Budowanie łańcucha GStreamer + Intel DL Streamer (Etap A oraz tryb Strobe z gvatrack + gvapython)."""

from __future__ import annotations

import json
from pathlib import Path

from detection.config import PipelineConfig, StageAConfig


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


def _resolve_preprocess_backend(
    device: str, configured: str | None, *, system_memory: bool = False
) -> str | None:
    if configured:
        return configured
    # Gdy wejście do gvadetect/gvaclassify jest w pamięci systemowej (video/x-raw,format=BGRx dla gvapython),
    # backendy VA (va-surface-sharing / va) wymagają VAMemory i mogą zerwać negocjację capsów na iGPU/NPU.
    # 'opencv' bezpiecznie robi pre-process, podczas gdy sama inferencja OpenVINO leci w 100% na GPU/NPU.
    if system_memory:
        return "opencv"
    device_upper = device.upper()
    if device_upper == "CPU":
        return "opencv"
    if device_upper == "GPU":
        return "va-surface-sharing"
    if device_upper == "NPU":
        return "va"
    return "opencv"


def build_gvadetect_element(cfg: PipelineConfig, *, system_memory: bool = False) -> str:
    """Buduje konfigurację wtyczki gvadetect dla lokalnego modelu OpenVINO IR."""
    vm = cfg.vehicle_model
    backend = _resolve_preprocess_backend(vm.device, vm.pre_process_backend, system_memory=system_memory)

    parts = [
        f'gvadetect model="{vm.xml.expanduser().resolve()}"',
        f"device={vm.device}",
        f"threshold={vm.threshold}",
        f"nireq={vm.nireq}",
        f"inference-interval={vm.inference_interval}",
    ]
    if backend:
        parts.append(f"pre-process-backend={backend}")
    if vm.ie_config:
        parts.append(f'ie-config="{vm.ie_config}"')
    if vm.labels is not None:
        parts.append(f'labels-file="{vm.labels.expanduser().resolve()}"')
    return " ".join(parts)


def build_gvatrack_element(cfg: PipelineConfig) -> str:
    """Buduje konfigurację wtyczki gvatrack (nadawanie object_id między klatkami)."""
    return f"gvatrack tracking-type={cfg.tracker.tracking_type}"


def build_gvaclassify_element(cfg: PipelineConfig, *, system_memory: bool = False) -> str:
    """Buduje konfigurację wtyczki gvaclassify dla lokalnego klasyfikatora ROI (ResNet-18 / CNN)."""
    clf = cfg.classifier
    assert clf.xml is not None and clf.model_proc is not None
    backend = _resolve_preprocess_backend(clf.device, clf.pre_process_backend, system_memory=system_memory)

    parts = [
        f'gvaclassify model="{clf.xml.expanduser().resolve()}"',
        f'model-proc="{clf.model_proc.expanduser().resolve()}"',
        f"object-class={clf.object_class}",
        "inference-region=roi-list",
        f"device={clf.device}",
        f"nireq={clf.nireq}",
        f"reclassify-interval={clf.reclassify_interval}",
    ]
    if backend:
        parts.append(f"pre-process-backend={backend}")
    if clf.ie_config:
        parts.append(f'ie-config="{clf.ie_config}"')
    return " ".join(parts)


def build_strobe_gvapython_element(
    config_path: Path | None = None,
    json_out: Path | None = None,
    strict_spec: bool = False,
    show_passive: bool = False,
    classifier_enabled: bool = False,
    classifier_threshold: float = 0.50,
    classifier_ema_alpha: float = 0.45,
    classifier_positive_label: str = "emergency",
    classifier_reclassify_interval: int = 3,
    classify_only: bool = False,
    strobe_mode: str = "delta",
    enable_white_flash: bool = False,
    class_memory_enabled: bool = True,
    unconfirmed_grace_seconds: float = 2.0,
    grace_min_confidence: float = 0.55,
) -> str:
    """Buduje element gvapython wywołujący StrobePipelineNode (ClassMemory + Δ-power/HSV/FFT + NMS + JSON)."""
    module_path = (Path(__file__).resolve().parent / "strobe_node.py").resolve()
    kwargs_payload = {
        "config_path": str(config_path.expanduser().resolve()) if config_path else "",
        "json_out": str(json_out.expanduser().resolve()) if json_out else "",
        "strict_spec": bool(strict_spec),
        "show_passive": bool(show_passive),
        "classifier_enabled": bool(classifier_enabled),
        "classifier_threshold": float(classifier_threshold),
        "classifier_ema_alpha": float(classifier_ema_alpha),
        "classifier_positive_label": str(classifier_positive_label),
        "classifier_reclassify_interval": int(classifier_reclassify_interval),
        "classify_only": bool(classify_only),
        "strobe_mode": str(strobe_mode),
        "enable_white_flash": bool(enable_white_flash),
        "class_memory_enabled": bool(class_memory_enabled),
        "unconfirmed_grace_seconds": float(unconfirmed_grace_seconds),
        "grace_min_confidence": float(grace_min_confidence),
    }
    kwarg_json = json.dumps(kwargs_payload, separators=(",", ":"))
    kwarg_escaped = kwarg_json.replace('"', '\\"')
    return (
        f'gvapython module="{module_path}" '
        f"class=StrobePipelineNode function=process_frame "
        f'kwarg="{kwarg_escaped}"'
    )


def build_pipeline(
    cfg: PipelineConfig,
    input_mp4: Path,
    output_mp4: Path | None = None,
    json_out: Path | None = None,
    config_path: Path | None = None,
    display: bool = False,
    benchmark: bool = False,
    stage_override: str | None = None,
    encoder_override: tuple[str, str] | None = None,
    stage_a_overlay: dict | None = None,
    jpeg_stream_out: Path | None = None,
    jpeg_quality: int = 80,
) -> str:
    """Tworzy kompletny łańcuch potoku Intel DL Streamer dla wybranego etapu ('a', 'classify' lub 'strobe').

    Gdy ``jpeg_stream_out`` jest ustawione (zwykle named pipe/FIFO), adnotowane klatki (z HUD)
    są dodatkowo kodowane do ciągłego strumienia JPEG (konkatenacja klatek) zapisywanego do tej ścieżki.
    Dla ``None`` wynik jest identyczny jak dotychczas.
    """
    stage = (stage_override or cfg.stage).lower()
    input_resolved = input_mp4.expanduser().resolve()
    if not input_resolved.is_file():
        raise FileNotFoundError(f"Nie znaleziono lokalnego pliku wideo: {input_resolved}")

    cfg.validate_local(stage_override=stage)
    uses_system_memory = stage in ("classify", "strobe")
    gvadetect = build_gvadetect_element(cfg, system_memory=uses_system_memory)

    if stage == "a":
        video_format = "BGRx"
        overlay = "gvawatermark"
        if stage_a_overlay is not None:
            video_format = "BGR"
            module = Path(__file__).resolve().parents[1] / "yolo_polishing" / "overlay.py"
            options = json.dumps(stage_a_overlay, separators=(",", ":")).replace('"', '\\"')
            overlay = (
                "gvametaconvert add-empty-results=true ! "
                f'gvapython module="{module}" class=YoloOverlay function=process_frame kwarg="{options}"'
            )
        core = (
            f'filesrc location="{input_resolved}" ! '
            f"decodebin3 ! "
            f"videoconvert ! video/x-raw,format={video_format} ! "
            f"queue ! "
            f"{gvadetect} ! "
            f"queue ! "
            f"{overlay} ! "
            f"gvafpscounter"
        )
    elif stage in ("classify", "strobe"):
        gvatrack = build_gvatrack_element(cfg)
        use_classifier = bool(cfg.classifier.enabled)
        gvaclassify_segment = (
            f"queue ! {build_gvaclassify_element(cfg, system_memory=True)} ! "
            if use_classifier
            else ""
        )
        strobe_node = build_strobe_gvapython_element(
            config_path=config_path,
            json_out=json_out,
            strict_spec=cfg.strobe.strict_spec,
            show_passive=cfg.strobe.show_passive,
            classifier_enabled=use_classifier,
            classifier_threshold=cfg.classifier.threshold,
            classifier_ema_alpha=cfg.classifier.track_ema_alpha,
            classifier_positive_label=cfg.classifier.positive_label,
            classifier_reclassify_interval=cfg.classifier.reclassify_interval,
            classify_only=(stage == "classify"),
            strobe_mode=cfg.strobe.mode,
            enable_white_flash=cfg.strobe.enable_white_flash,
            class_memory_enabled=cfg.class_memory.enabled,
            unconfirmed_grace_seconds=cfg.strobe.unconfirmed_grace_seconds,
            grace_min_confidence=cfg.strobe.grace_min_confidence,
        )
        core = (
            f'filesrc location="{input_resolved}" ! '
            f"decodebin3 ! "
            f"videoconvert ! video/x-raw,format=BGRx ! "
            f"queue ! "
            f"{gvadetect} ! "
            f"queue ! "
            f"{gvatrack} ! "
            f"{gvaclassify_segment}"
            f"queue ! "
            f"{strobe_node} ! "
            f"gvafpscounter"
        )
    else:
        raise ValueError(f"Nieobsługiwany stage: {stage}")

    jpeg_branch = None
    if jpeg_stream_out is not None:
        if not 1 <= int(jpeg_quality) <= 100:
            raise ValueError(f"jpeg_quality musi być z przedziału [1, 100], podano: {jpeg_quality}")
        jpeg_branch = (
            f"queue ! videoconvert ! jpegenc quality={int(jpeg_quality)} ! "
            f'filesink location="{jpeg_stream_out}" sync=false buffer-mode=unbuffered'
        )
        if output_mp4 is None and not display:
            return f"{core} ! {jpeg_branch}"

    if benchmark or (output_mp4 is None and not display):
        return f"{core} ! fakesink sync=false"

    if display and output_mp4 is None:
        if jpeg_branch:
            return (
                f"{core} ! tee name=t "
                f"t. ! {jpeg_branch} "
                f"t. ! queue ! videoconvert ! autovideosink sync=false"
            )
        return f"{core} ! videoconvert ! autovideosink sync=false"

    assert output_mp4 is not None
    output_resolved = output_mp4.expanduser().resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)

    dev_upper = cfg.vehicle_model.device.upper()
    prefer_hw = any(tok in dev_upper for tok in ("GPU", "NPU", "AUTO"))
    encoder, parser = encoder_override or pick_h264_encoder(prefer_hw=prefer_hw)
    parser_segment = f"{parser} ! " if parser else ""

    file_branch = (
        f"queue ! videoconvert ! video/x-raw,format=I420 ! "
        f"{encoder} ! {parser_segment}mp4mux ! "
        f'filesink location="{output_resolved}"'
    )

    if display or jpeg_branch:
        extra = "t. ! queue ! videoconvert ! autovideosink sync=false" if display else ""
        jpeg_part = f"t. ! {jpeg_branch} " if jpeg_branch else ""
        return f"{core} ! tee name=t t. ! {file_branch} {jpeg_part}{extra}".rstrip()

    return f"{core} ! {file_branch}"


def build_stage_a_pipeline(
    cfg: StageAConfig,
    input_mp4: Path,
    output_mp4: Path | None = None,
    display: bool = False,
    benchmark: bool = False,
    encoder_override: tuple[str, str] | None = None,
) -> str:
    """Wrapper wstecznej kompatybilności dla Etapu A."""
    return build_pipeline(
        cfg=cfg,
        input_mp4=input_mp4,
        output_mp4=output_mp4,
        display=display,
        benchmark=benchmark,
        stage_override="a",
        encoder_override=encoder_override,
    )
