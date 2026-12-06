"""Vision inference module for YOLOv11n damage detection."""

from src.vision.detector import DamageDetector, detect_damage, load_model

__all__ = ["DamageDetector", "detect_damage", "load_model"]
