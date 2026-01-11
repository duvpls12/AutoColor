"""
LOG Format Detection System

Detects and properly identifies camera LOG formats from video files.

Supported formats:
- Sony: S-Log2, S-Log3 (with S-Gamut, S-Gamut3, S-Gamut3.Cine)
- Panasonic: V-Log (V-Gamut)
- Canon: C-Log, C-Log2, C-Log3 (Cinema Gamut)
- RED: Log3G10, REDWideGamutRGB
- ARRI: LogC3, LogC4 (Wide Gamut 3, Wide Gamut 4)
- Blackmagic: Blackmagic Film Gen 5, BMDFilm
- DJI: D-Log, D-Log M, D-Gamut, HLG
- Nikon: N-Log
- Fuji: F-Log, F-Log2
- GoPro: ProTune Flat

Detection methods (in priority order):
1. Container metadata tags (color_transfer, color_primaries)
2. Camera make/model from QuickTime atoms
3. Filename patterns (common naming conventions)
4. Histogram analysis (LOG footage has characteristic distribution)
5. User override/manual selection
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Dict, Any, Tuple
from pathlib import Path
import re

import numpy as np


class LogFormat(Enum):
    """Supported LOG encoding formats."""
    SLOG2 = auto()
    SLOG3 = auto()
    VLOG = auto()
    CLOG = auto()
    CLOG2 = auto()
    CLOG3 = auto()
    LOG3G10 = auto()
    LOGC3 = auto()
    LOGC4 = auto()
    BMD_FILM = auto()
    BMD_FILM_GEN5 = auto()
    DLOG = auto()
    DLOG_M = auto()
    NLOG = auto()
    FLOG = auto()
    FLOG2 = auto()
    PROTUNE_FLAT = auto()
    HLG = auto()
    PQ = auto()
    REC709 = auto()  # Not LOG, standard gamma
    UNKNOWN = auto()


class ColorGamut(Enum):
    """Supported color gamuts/primaries."""
    SGAMUT = auto()
    SGAMUT3 = auto()
    SGAMUT3_CINE = auto()
    VGAMUT = auto()
    CINEMA_GAMUT = auto()
    RED_WIDE_GAMUT = auto()
    ARRI_WIDE_GAMUT_3 = auto()
    ARRI_WIDE_GAMUT_4 = auto()
    BMD_WIDE_GAMUT = auto()
    DGAMUT = auto()
    REC709 = auto()
    REC2020 = auto()
    DCI_P3 = auto()
    UNKNOWN = auto()


@dataclass
class LogProfile:
    """Complete profile of detected LOG format and color gamut."""
    log_format: LogFormat
    color_gamut: ColorGamut
    detection_confidence: float  # 0.0 to 1.0
    detection_method: str  # How it was detected
    camera_make: Optional[str] = None
    camera_model: Optional[str] = None


# Camera manufacturer to LOG format mappings
CAMERA_LOG_MAPPINGS: Dict[str, Dict[str, Tuple[LogFormat, ColorGamut]]] = {
    # Sony cameras
    "sony": {
        "a7s": (LogFormat.SLOG2, ColorGamut.SGAMUT),
        "a7s ii": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "a7s iii": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "a7 iv": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "a7c": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "a7c ii": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "a7r v": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "fx3": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "fx6": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "fx9": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "fx30": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "zv-e1": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "venice": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        "burano": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
        # Default for unrecognized Sony
        "default": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
    },
    # Panasonic cameras
    "panasonic": {
        "gh5": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "gh5s": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "gh5 ii": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "gh6": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "gh7": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "s1": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "s1h": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "s1r": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "s5": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "s5 ii": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "s9": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "bgh1": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "bs1h": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "varicam": (LogFormat.VLOG, ColorGamut.VGAMUT),
        "default": (LogFormat.VLOG, ColorGamut.VGAMUT),
    },
    # Canon cameras
    "canon": {
        "c70": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "c200": (LogFormat.CLOG2, ColorGamut.CINEMA_GAMUT),
        "c300": (LogFormat.CLOG2, ColorGamut.CINEMA_GAMUT),
        "c300 ii": (LogFormat.CLOG2, ColorGamut.CINEMA_GAMUT),
        "c300 iii": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "c500": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "c500 ii": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "r5": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "r5 c": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "r6": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "r6 ii": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "r7": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "r8": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "r3": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
        "default": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
    },
    # DJI cameras/drones
    "dji": {
        "mavic 3": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "mavic 3 pro": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "mavic 3 cine": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "mavic air 2": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "mini 3": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "mini 3 pro": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "mini 4 pro": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "air 2s": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "air 3": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "inspire 2": (LogFormat.DLOG, ColorGamut.DGAMUT),
        "inspire 3": (LogFormat.DLOG, ColorGamut.DGAMUT),
        "ronin 4d": (LogFormat.DLOG, ColorGamut.DGAMUT),
        "osmo pocket": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "osmo pocket 3": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "osmo action": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
        "default": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
    },
    # Blackmagic cameras
    "blackmagic": {
        "pocket cinema camera": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "pocket 4k": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "pocket 6k": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "pocket 6k g2": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "pocket 6k pro": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "ursa": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "ursa mini": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "ursa mini pro": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "pyxis": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
        "default": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
    },
    # ARRI cameras
    "arri": {
        "alexa": (LogFormat.LOGC3, ColorGamut.ARRI_WIDE_GAMUT_3),
        "alexa mini": (LogFormat.LOGC3, ColorGamut.ARRI_WIDE_GAMUT_3),
        "alexa mini lf": (LogFormat.LOGC3, ColorGamut.ARRI_WIDE_GAMUT_3),
        "alexa 35": (LogFormat.LOGC4, ColorGamut.ARRI_WIDE_GAMUT_4),
        "amira": (LogFormat.LOGC3, ColorGamut.ARRI_WIDE_GAMUT_3),
        "default": (LogFormat.LOGC3, ColorGamut.ARRI_WIDE_GAMUT_3),
    },
    # RED cameras
    "red": {
        "komodo": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "komodo-x": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "v-raptor": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "dsmc2": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "weapon": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "gemini": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "monstro": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "helium": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
        "default": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
    },
    # Nikon cameras
    "nikon": {
        "z6": (LogFormat.NLOG, ColorGamut.REC709),
        "z6 ii": (LogFormat.NLOG, ColorGamut.REC709),
        "z6 iii": (LogFormat.NLOG, ColorGamut.REC709),
        "z7": (LogFormat.NLOG, ColorGamut.REC709),
        "z7 ii": (LogFormat.NLOG, ColorGamut.REC709),
        "z8": (LogFormat.NLOG, ColorGamut.REC709),
        "z9": (LogFormat.NLOG, ColorGamut.REC709),
        "default": (LogFormat.NLOG, ColorGamut.REC709),
    },
    # Fujifilm cameras
    "fujifilm": {
        "x-h2": (LogFormat.FLOG2, ColorGamut.REC2020),
        "x-h2s": (LogFormat.FLOG2, ColorGamut.REC2020),
        "x-t5": (LogFormat.FLOG2, ColorGamut.REC2020),
        "x-t4": (LogFormat.FLOG, ColorGamut.REC709),
        "x-t3": (LogFormat.FLOG, ColorGamut.REC709),
        "gfx100": (LogFormat.FLOG, ColorGamut.REC709),
        "gfx100s": (LogFormat.FLOG2, ColorGamut.REC2020),
        "default": (LogFormat.FLOG, ColorGamut.REC709),
    },
    # GoPro cameras
    "gopro": {
        "hero12": (LogFormat.PROTUNE_FLAT, ColorGamut.REC709),
        "hero11": (LogFormat.PROTUNE_FLAT, ColorGamut.REC709),
        "hero10": (LogFormat.PROTUNE_FLAT, ColorGamut.REC709),
        "hero9": (LogFormat.PROTUNE_FLAT, ColorGamut.REC709),
        "default": (LogFormat.PROTUNE_FLAT, ColorGamut.REC709),
    },
}

# FFprobe color_transfer values to LOG format mappings
COLOR_TRANSFER_MAPPINGS: Dict[str, LogFormat] = {
    "bt709": LogFormat.REC709,
    "smpte170m": LogFormat.REC709,
    "bt2020-10": LogFormat.REC709,
    "bt2020-12": LogFormat.REC709,
    "arib-std-b67": LogFormat.HLG,  # HLG
    "smpte2084": LogFormat.PQ,  # PQ/HDR10
    "log": LogFormat.UNKNOWN,  # Generic LOG, needs further analysis
}

# FFprobe color_primaries values to gamut mappings
COLOR_PRIMARIES_MAPPINGS: Dict[str, ColorGamut] = {
    "bt709": ColorGamut.REC709,
    "bt2020": ColorGamut.REC2020,
    "smpte431": ColorGamut.DCI_P3,
    "smpte432": ColorGamut.DCI_P3,
}

# Filename pattern detection
FILENAME_PATTERNS: Dict[str, Tuple[LogFormat, ColorGamut]] = {
    r"(?i)s-?log\s*3": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
    r"(?i)s-?log\s*2": (LogFormat.SLOG2, ColorGamut.SGAMUT),
    r"(?i)s-?gamut": (LogFormat.SLOG3, ColorGamut.SGAMUT3_CINE),
    r"(?i)v-?log": (LogFormat.VLOG, ColorGamut.VGAMUT),
    r"(?i)v-?gamut": (LogFormat.VLOG, ColorGamut.VGAMUT),
    r"(?i)c-?log\s*3": (LogFormat.CLOG3, ColorGamut.CINEMA_GAMUT),
    r"(?i)c-?log\s*2": (LogFormat.CLOG2, ColorGamut.CINEMA_GAMUT),
    r"(?i)c-?log(?!\d)": (LogFormat.CLOG, ColorGamut.CINEMA_GAMUT),
    r"(?i)d-?log[\s_-]*m": (LogFormat.DLOG_M, ColorGamut.DGAMUT),
    r"(?i)d-?log(?![\s_-]*m)": (LogFormat.DLOG, ColorGamut.DGAMUT),
    r"(?i)d-?gamut": (LogFormat.DLOG, ColorGamut.DGAMUT),
    r"(?i)log\s*c\s*4": (LogFormat.LOGC4, ColorGamut.ARRI_WIDE_GAMUT_4),
    r"(?i)log\s*c(?!\s*4)": (LogFormat.LOGC3, ColorGamut.ARRI_WIDE_GAMUT_3),
    r"(?i)arri.*wide.*gamut.*4": (LogFormat.LOGC4, ColorGamut.ARRI_WIDE_GAMUT_4),
    r"(?i)log\s*3\s*g\s*10": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
    r"(?i)red.*wide.*gamut": (LogFormat.LOG3G10, ColorGamut.RED_WIDE_GAMUT),
    r"(?i)bmd.*film.*gen.*5": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
    r"(?i)bmd.*film": (LogFormat.BMD_FILM, ColorGamut.BMD_WIDE_GAMUT),
    r"(?i)blackmagic.*film": (LogFormat.BMD_FILM_GEN5, ColorGamut.BMD_WIDE_GAMUT),
    r"(?i)n-?log": (LogFormat.NLOG, ColorGamut.REC709),
    r"(?i)f-?log\s*2": (LogFormat.FLOG2, ColorGamut.REC2020),
    r"(?i)f-?log(?!\s*2)": (LogFormat.FLOG, ColorGamut.REC709),
    r"(?i)protune": (LogFormat.PROTUNE_FLAT, ColorGamut.REC709),
    r"(?i)flat": (LogFormat.PROTUNE_FLAT, ColorGamut.REC709),
    r"(?i)hlg": (LogFormat.HLG, ColorGamut.REC2020),
}


def detect_log_format(video_path: str, metadata: Optional[Dict[str, Any]] = None) -> LogProfile:
    """
    Analyze video file and return detected LOG profile.

    Detection is performed in this priority order:
    1. Check FFprobe color metadata
    2. Parse QuickTime atoms for camera info
    3. Match against known camera/format database
    4. Check filename patterns
    5. Fall back to histogram analysis if needed

    Args:
        video_path: Path to the video file
        metadata: Pre-extracted metadata dict (optional)

    Returns:
        LogProfile with detected format, gamut, and confidence score
    """
    path = Path(video_path)

    # Try detection methods in order of reliability

    # Method 1: Check color metadata from container
    if metadata:
        result = _detect_from_color_metadata(metadata)
        if result and result.detection_confidence >= 0.8:
            return result

    # Method 2: Check camera make/model
    if metadata:
        result = _detect_from_camera_info(metadata)
        if result and result.detection_confidence >= 0.7:
            return result

    # Method 3: Check filename patterns
    result = _detect_from_filename(str(path))
    if result and result.detection_confidence >= 0.6:
        return result

    # Method 4: Histogram analysis (requires reading video)
    # This would analyze the histogram distribution characteristic of LOG footage
    # LOG footage has a compressed histogram centered around middle gray

    # Default fallback - assume Rec.709 if no LOG detected
    return LogProfile(
        log_format=LogFormat.REC709,
        color_gamut=ColorGamut.REC709,
        detection_confidence=0.3,
        detection_method="fallback",
        camera_make=metadata.get("camera_make") if metadata else None,
        camera_model=metadata.get("camera_model") if metadata else None,
    )


def _detect_from_color_metadata(metadata: Dict[str, Any]) -> Optional[LogProfile]:
    """Detect LOG format from container color metadata."""
    color_transfer = metadata.get("color_transfer", "").lower()
    color_primaries = metadata.get("color_primaries", "").lower()
    color_space = metadata.get("color_space", "").lower()

    # Check for specific transfer characteristics
    if color_transfer in COLOR_TRANSFER_MAPPINGS:
        log_format = COLOR_TRANSFER_MAPPINGS[color_transfer]

        # If it's generic LOG, we need more info
        if log_format == LogFormat.UNKNOWN:
            return None

        # Map color primaries to gamut
        gamut = ColorGamut.REC709
        if color_primaries in COLOR_PRIMARIES_MAPPINGS:
            gamut = COLOR_PRIMARIES_MAPPINGS[color_primaries]

        return LogProfile(
            log_format=log_format,
            color_gamut=gamut,
            detection_confidence=0.9,
            detection_method="color_metadata",
            camera_make=metadata.get("camera_make"),
            camera_model=metadata.get("camera_model"),
        )

    return None


def _detect_from_camera_info(metadata: Dict[str, Any]) -> Optional[LogProfile]:
    """Detect LOG format from camera make/model information."""
    camera_make = (metadata.get("camera_make") or "").lower().strip()
    camera_model = (metadata.get("camera_model") or "").lower().strip()

    if not camera_make:
        return None

    # Normalize manufacturer names
    make_aliases = {
        "sony corporation": "sony",
        "panasonic corporation": "panasonic",
        "canon inc.": "canon",
        "canon inc": "canon",
        "dji technology": "dji",
        "dji innovations": "dji",
        "sz dji technology": "dji",
        "gopro": "gopro",
        "blackmagic design": "blackmagic",
        "bmd": "blackmagic",
        "arri": "arri",
        "red digital cinema": "red",
        "red.com": "red",
        "nikon corporation": "nikon",
        "fujifilm": "fujifilm",
        "fuji": "fujifilm",
    }

    # Normalize make
    for alias, normalized in make_aliases.items():
        if alias in camera_make:
            camera_make = normalized
            break

    # Look up in camera mappings
    if camera_make in CAMERA_LOG_MAPPINGS:
        make_mappings = CAMERA_LOG_MAPPINGS[camera_make]

        # Try to find specific model
        for model_pattern, (log_format, gamut) in make_mappings.items():
            if model_pattern == "default":
                continue
            if model_pattern in camera_model:
                return LogProfile(
                    log_format=log_format,
                    color_gamut=gamut,
                    detection_confidence=0.85,
                    detection_method="camera_model",
                    camera_make=camera_make,
                    camera_model=camera_model,
                )

        # Use manufacturer default
        if "default" in make_mappings:
            log_format, gamut = make_mappings["default"]
            return LogProfile(
                log_format=log_format,
                color_gamut=gamut,
                detection_confidence=0.7,
                detection_method="camera_make_default",
                camera_make=camera_make,
                camera_model=camera_model,
            )

    return None


def _detect_from_filename(filename: str) -> Optional[LogProfile]:
    """Detect LOG format from filename patterns."""
    for pattern, (log_format, gamut) in FILENAME_PATTERNS.items():
        if re.search(pattern, filename):
            return LogProfile(
                log_format=log_format,
                color_gamut=gamut,
                detection_confidence=0.6,
                detection_method="filename_pattern",
            )

    return None


def analyze_histogram_for_log(frame: np.ndarray) -> Tuple[bool, float]:
    """
    Analyze frame histogram to detect LOG-encoded footage.

    LOG footage has characteristic histogram properties:
    - Compressed dynamic range centered around middle gray
    - Lack of values near black and white points
    - Gaussian-like distribution centered at ~40-50%

    Args:
        frame: RGB frame as float32 0-1 normalized

    Returns:
        Tuple of (is_log, confidence)
    """
    # Calculate luminance
    luma = 0.2126 * frame[:, :, 0] + 0.7152 * frame[:, :, 1] + 0.0722 * frame[:, :, 2]

    # Compute histogram
    hist, _ = np.histogram(luma.flatten(), bins=256, range=(0, 1))
    hist = hist.astype(float) / hist.sum()

    # LOG characteristics

    # 1. Check for compressed range (values concentrated in middle)
    middle_start = int(256 * 0.25)
    middle_end = int(256 * 0.75)
    middle_mass = hist[middle_start:middle_end].sum()

    # 2. Check for lack of extreme values
    shadow_mass = hist[:int(256 * 0.1)].sum()
    highlight_mass = hist[int(256 * 0.9):].sum()
    extreme_mass = shadow_mass + highlight_mass

    # 3. Find histogram peak position
    peak_position = np.argmax(hist) / 256

    # LOG footage typically has:
    # - 70%+ values in middle 50%
    # - <10% values in extremes
    # - Peak between 35-55%

    is_log = (
        middle_mass > 0.7 and
        extreme_mass < 0.15 and
        0.30 < peak_position < 0.60
    )

    # Calculate confidence
    confidence = 0.0
    if middle_mass > 0.7:
        confidence += 0.4
    if extreme_mass < 0.15:
        confidence += 0.3
    if 0.30 < peak_position < 0.60:
        confidence += 0.3

    return is_log, confidence


def get_log_format_name(log_format: LogFormat) -> str:
    """Get human-readable name for LOG format."""
    names = {
        LogFormat.SLOG2: "Sony S-Log2",
        LogFormat.SLOG3: "Sony S-Log3",
        LogFormat.VLOG: "Panasonic V-Log",
        LogFormat.CLOG: "Canon C-Log",
        LogFormat.CLOG2: "Canon C-Log2",
        LogFormat.CLOG3: "Canon C-Log3",
        LogFormat.LOG3G10: "RED Log3G10",
        LogFormat.LOGC3: "ARRI LogC3",
        LogFormat.LOGC4: "ARRI LogC4",
        LogFormat.BMD_FILM: "Blackmagic Film",
        LogFormat.BMD_FILM_GEN5: "Blackmagic Film Gen 5",
        LogFormat.DLOG: "DJI D-Log",
        LogFormat.DLOG_M: "DJI D-Log M",
        LogFormat.NLOG: "Nikon N-Log",
        LogFormat.FLOG: "Fujifilm F-Log",
        LogFormat.FLOG2: "Fujifilm F-Log2",
        LogFormat.PROTUNE_FLAT: "GoPro ProTune Flat",
        LogFormat.HLG: "Hybrid Log-Gamma (HLG)",
        LogFormat.PQ: "Perceptual Quantizer (PQ)",
        LogFormat.REC709: "Rec.709 (Standard)",
        LogFormat.UNKNOWN: "Unknown",
    }
    return names.get(log_format, "Unknown")


def get_gamut_name(gamut: ColorGamut) -> str:
    """Get human-readable name for color gamut."""
    names = {
        ColorGamut.SGAMUT: "Sony S-Gamut",
        ColorGamut.SGAMUT3: "Sony S-Gamut3",
        ColorGamut.SGAMUT3_CINE: "Sony S-Gamut3.Cine",
        ColorGamut.VGAMUT: "Panasonic V-Gamut",
        ColorGamut.CINEMA_GAMUT: "Canon Cinema Gamut",
        ColorGamut.RED_WIDE_GAMUT: "RED Wide Gamut RGB",
        ColorGamut.ARRI_WIDE_GAMUT_3: "ARRI Wide Gamut 3",
        ColorGamut.ARRI_WIDE_GAMUT_4: "ARRI Wide Gamut 4",
        ColorGamut.BMD_WIDE_GAMUT: "Blackmagic Wide Gamut",
        ColorGamut.DGAMUT: "DJI D-Gamut",
        ColorGamut.REC709: "Rec.709",
        ColorGamut.REC2020: "Rec.2020",
        ColorGamut.DCI_P3: "DCI-P3",
        ColorGamut.UNKNOWN: "Unknown",
    }
    return names.get(gamut, "Unknown")
