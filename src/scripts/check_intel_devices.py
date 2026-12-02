#!/usr/bin/env python3
"""Diagnostyka środowiska Intel (iGPU / NPU / CPU, OpenVINO, GStreamer VAAPI i smoke-test modeli).

Uruchom wewnątrz kontenera backend lub dlstreamer:
    python3 /app/scripts/check_intel_devices.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import numpy as np


DEFAULT_YOLO_XML = Path("/app/models/openvino/yolo11s-binary-best/FP16/yolo11s-binary-best.xml")
DEFAULT_RESNET_XML = Path("/app/models/openvino/resnet18-verifier/FP16/model.xml")


def _check_device_nodes() -> None:
    print("=== 1. Węzły urządzeń w kontenerze ===")
    print(f"UID={os.getuid()} GID={os.getgid()} GROUPS={os.getgroups()}")
    for node_dir in (Path("/dev/dri"), Path("/dev/accel")):
        if not node_dir.exists():
            print(f"  [BRAK] {node_dir} (nie podmontowane lub brak sprzętu na hoście)")
            continue
        entries = sorted(p for p in node_dir.iterdir() if p.is_char_device())
        for p in entries:
            st = p.stat()
            r_ok = os.access(p, os.R_OK)
            w_ok = os.access(p, os.W_OK)
            status = "OK (rw)" if (r_ok and w_ok) else "BRAK UPRAWNIEŃ! (sprawdź RENDER_GID / VIDEO_GID / ACCEL_GID)"
            print(f"  {p}  mode={oct(st.st_mode & 0o777)} gid={st.st_gid} -> {status}")


def _check_openvino() -> list[str]:
    print("\n=== 2. OpenVINO available_devices ===")
    try:
        import openvino as ov
    except Exception as exc:
        print(f"  [BŁĄD] Nie można zaimportować openvino: {exc}")
        return []

    print(f"  OpenVINO version: {ov.__version__}")
    core = ov.Core()
    devices = list(core.available_devices)
    print(f"  available_devices: {devices}")
    for dev in devices:
        try:
            full_name = core.get_property(dev, "FULL_DEVICE_NAME")
        except Exception:
            full_name = "?"
        print(f"    - {dev:<6} : {full_name}")
    return devices


def _check_gstreamer() -> None:
    print("\n=== 3. Elementy GStreamer / Intel DL Streamer ===")
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
    except Exception as exc:
        print(f"  [BŁĄD] GStreamer niedostępny: {exc}")
        return

    elements = [
        "gvadetect",
        "gvatrack",
        "gvaclassify",
        "gvapython",
        "gvafpscounter",
        "vah264dec",
        "vah264enc",
        "vapostproc",
        "jpegenc",
        "openh264enc",
    ]
    for elem in elements:
        found = Gst.ElementFactory.find(elem) is not None
        tag = "OK" if found else "brak"
        print(f"  {elem:<16}: {tag}")


def _smoke_test_model(xml_path: Path, devices: list[str], label: str) -> None:
    print(f"\n=== 4. Smoke-test modelu {label} ({xml_path.name}) ===")
    if not xml_path.is_file():
        print(f"  [POMINIĘTO] Brak pliku modelu: {xml_path}")
        return

    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(xml_path))
    inp = model.inputs[0]
    shape = [int(d) for d in inp.shape]
    dummy = np.zeros(shape, dtype=np.float32)

    test_order = [d for d in ("GPU", "NPU", "CPU") if d in devices]
    for dev in test_order:
        t0 = time.perf_counter()
        try:
            compiled = core.compile_model(
                model,
                dev,
                {"PERFORMANCE_HINT": "THROUGHPUT"},
            )
            t_compile = time.perf_counter() - t0
            req = compiled.create_infer_request()
            # 1 rozgrzewka + 5 pomiarów
            req.infer({0: dummy})
            t1 = time.perf_counter()
            runs = 5
            for _ in range(runs):
                req.infer({0: dummy})
            avg_ms = (time.perf_counter() - t1) * 1000.0 / runs
            print(f"  [{dev:<3}] OK | kompilacja={t_compile:5.2f} s | inferencja={avg_ms:6.2f} ms (~{1000.0/avg_ms:5.1f} FPS)")
        except Exception as exc:
            print(f"  [{dev:<3}] BŁĄD: {exc}")


def main() -> int:
    _check_device_nodes()
    devices = _check_openvino()
    _check_gstreamer()
    if devices:
        _smoke_test_model(DEFAULT_YOLO_XML, devices, "YOLO11s-binary FP16")
        if DEFAULT_RESNET_XML.is_file():
            _smoke_test_model(DEFAULT_RESNET_XML, devices, "ResNet-18 Verifier FP16")

    print("\n=== Podsumowanie ===")
    has_gpu = any(d.startswith("GPU") for d in devices)
    has_npu = any(d.startswith("NPU") for d in devices)
    if has_gpu and has_npu:
        print("  Wykryto Intel iGPU + NPU! Zalecane uruchomienie:")
        print("    PIPELINE_DEVICE=GPU ./scripts/run_intel.sh up")
        print("    # lub NPU:       PIPELINE_DEVICE=NPU ./scripts/run_intel.sh up")
        print("    # lub iGPU+NPU:  PIPELINE_DEVICE=MULTI:GPU,NPU ./scripts/run_intel.sh up")
    elif has_gpu:
        print("  Wykryto Intel iGPU! Zalecane uruchomienie:")
        print("    PIPELINE_DEVICE=GPU ./scripts/run_intel.sh up")
    elif has_npu:
        print("  Wykryto Intel NPU! Zalecane uruchomienie:")
        print("    PIPELINE_DEVICE=NPU ./scripts/run_intel.sh up")
    else:
        print("  Wykryto wyłącznie CPU (brak Intel iGPU/NPU w kontenerze).")
        print("  Na laptopie z Intelem sprawdź: sterowniki iGPU/NPU na hoście oraz ./scripts/run_intel.sh check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
