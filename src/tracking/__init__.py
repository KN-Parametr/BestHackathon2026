"""Moduł analizy migających świateł uprzywilejowanych (HSV + FFT + lightbar_box_2d + JSON)."""

from tracking.frequency import FrequencyConfig, FrequencyMetrics, analyze_signal
from tracking.json_contract import JsonFrameWriter, format_frame_result, validate_frame_result
from tracking.photometry import PhotometryConfig, PhotometrySample, analyze_roi_photometry, extract_canonical_roi
from tracking.strobe_detector import (
    ActiveVehicle,
    Box2D,
    StrobeConfig,
    StrobeDetector,
    VehicleObservation,
)

__all__ = [
    "ActiveVehicle",
    "Box2D",
    "FrequencyConfig",
    "FrequencyMetrics",
    "JsonFrameWriter",
    "PhotometryConfig",
    "PhotometrySample",
    "StrobeConfig",
    "StrobeDetector",
    "VehicleObservation",
    "analyze_roi_photometry",
    "analyze_signal",
    "extract_canonical_roi",
    "format_frame_result",
    "validate_frame_result",
]
