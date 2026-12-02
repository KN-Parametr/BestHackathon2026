"""Formatowanie, walidacja i zapis wyjściowego JSON-a zgodnie ze specyfikacją i frontendem."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tracking.strobe_detector import ActiveVehicle


def format_frame_result(
    active_vehicles: list[ActiveVehicle],
    *,
    strict_spec: bool = False,
) -> dict[str, Any]:
    """Tworzy słownik wyniku dla pojedynczej klatki zgodny z kartka2.jpeg i frontend/contract.ts.

    Gwarancja kontraktu:
      - pojazdy w stanie wstępnej analizy dachu (strobe_confirmed=False / ANALYZE) NIE wywołują
        alarmu emergency_active; dopiero potwierdzone miganie awansuje pojazd do emergency_active=True,
      - gdy emergency_active == False, lista vehicles jest ZAWSZE pusta [].
    """
    confirmed_vehicles = [v for v in active_vehicles if v.strobe_confirmed]
    if not confirmed_vehicles:
        return {"emergency_active": False, "vehicles": []}

    vehicles_out: list[dict[str, Any]] = []
    for v in confirmed_vehicles:
        conf = max(0.0, min(1.0, round(float(v.confidence), 4)))
        entry: dict[str, Any] = {
            "confidence": conf,
            "box_2d": v.box_2d.to_list(),
        }
        if v.lightbar_box_2d is not None:
            entry["lightbar_box_2d"] = v.lightbar_box_2d.to_list()
        if not strict_spec:
            entry["vehicle_type"] = v.vehicle_type
            entry["flash_hz"] = round(float(v.flash_hz), 2)
        vehicles_out.append(entry)

    return {
        "emergency_active": True,
        "vehicles": vehicles_out,
    }


def validate_frame_result(payload: dict[str, Any]) -> bool:
    """Walidacja 1:1 zgodna z parseFrameResult z frontend/src/shared/contract.ts."""
    if not isinstance(payload, dict):
        return False
    emergency_active = payload.get("emergency_active")
    vehicles = payload.get("vehicles")
    if not isinstance(emergency_active, bool) or not isinstance(vehicles, list):
        return False
    if emergency_active != (len(vehicles) > 0):
        return False

    for v in vehicles:
        if not isinstance(v, dict):
            return False
        conf = v.get("confidence")
        box = v.get("box_2d")
        lbox = v.get("lightbar_box_2d")
        if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            return False
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(isinstance(n, (int, float)) for n in box)
            or box[0] < 0
            or box[1] < 0
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            return False
        if lbox is not None and (
            not isinstance(lbox, list)
            or len(lbox) != 4
            or not all(isinstance(n, (int, float)) for n in lbox)
            or lbox[0] < 0
            or lbox[1] < 0
            or lbox[0] >= lbox[2]
            or lbox[1] >= lbox[3]
        ):
            return False
    return True


class JsonFrameWriter:
    """Zapisuje metadane per klatka jako .jsonl (streaming, 1 linia = 1 klatka) lub tablicę .json."""

    def __init__(self, output_path: Path | None, strict_spec: bool = False) -> None:
        self.output_path = output_path.expanduser().resolve() if output_path else None
        self.strict_spec = strict_spec
        self._is_jsonl = (
            self.output_path is not None and self.output_path.suffix.lower() == ".jsonl"
        )
        self._fh = None
        self._buffer: list[dict[str, Any]] = []
        self.frames_written = 0
        self.emergency_frames = 0

        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            if self._is_jsonl:
                self._fh = self.output_path.open("w", encoding="utf-8")

    def write(self, active_vehicles: list[ActiveVehicle]) -> dict[str, Any]:
        payload = format_frame_result(active_vehicles, strict_spec=self.strict_spec)
        self.frames_written += 1
        if payload["emergency_active"]:
            self.emergency_frames += 1

        if self.output_path is not None:
            if self._is_jsonl and self._fh is not None:
                self._fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._fh.flush()
            else:
                self._buffer.append(payload)
        return payload

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        elif self.output_path is not None and not self._is_jsonl:
            self.output_path.write_text(
                json.dumps(self._buffer, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
