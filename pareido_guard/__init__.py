"""PareidoGuard - deterministic pareidolia-cue scanner for images (no AI, no API)."""

__version__ = "0.1.0"

from pareido_guard.scanner import scan, scan_array, Region, ScanResult

__all__ = ["scan", "scan_array", "Region", "ScanResult", "__version__"]
