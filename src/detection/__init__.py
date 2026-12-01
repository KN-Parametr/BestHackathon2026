"""Pakiet detekcji oparty o Intel DL Streamer i lokalne modele OpenVINO IR."""

from detection.config import StageAConfig, VehicleModelConfig, load_config

__all__ = [
    "StageAConfig",
    "VehicleModelConfig",
    "load_config",
]
