"""
Color Cast Detection and Removal

Detects and corrects unwanted color tints in footage.

Methods:
1. Statistical analysis of neutral regions
2. Histogram analysis per channel
3. Gray world deviation
4. Skin tone reference (if present)
"""

from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any

import numpy as np
import cv2


@dataclass
class ColorCastInfo:
    """Information about detected color cast."""
    has_cast: bool
    cast_color: Tuple[float, float, float]  # RGB of cast
    cast_strength: float  # 0-1, how strong the cast is
    dominant_channel: str  # "red", "green", "blue", or "none"
    correction: Tuple[float, float, float]  # RGB multipliers to remove


def detect_color_cast(
    frame_rgb: np.ndarray,
    threshold: float = 0.05
) -> ColorCastInfo:
    """
    Detect color cast in frame.

    Analyzes deviation from neutral gray in mid-tones.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        threshold: Minimum deviation to consider a cast (0.05 = 5%)

    Returns:
        ColorCastInfo with detection results
    """
    # Focus on mid-tones (avoid extremes that might be intentional)
    luma = 0.2126 * frame_rgb[:, :, 0] + 0.7152 * frame_rgb[:, :, 1] + 0.0722 * frame_rgb[:, :, 2]
    midtone_mask = (luma > 0.2) & (luma < 0.8)

    if np.sum(midtone_mask) < 1000:
        # Not enough mid-tone pixels
        return ColorCastInfo(
            has_cast=False,
            cast_color=(0, 0, 0),
            cast_strength=0,
            dominant_channel="none",
            correction=(1.0, 1.0, 1.0)
        )

    # Calculate mean of each channel in mid-tones
    r_mean = np.mean(frame_rgb[:, :, 0][midtone_mask])
    g_mean = np.mean(frame_rgb[:, :, 1][midtone_mask])
    b_mean = np.mean(frame_rgb[:, :, 2][midtone_mask])

    overall_mean = (r_mean + g_mean + b_mean) / 3

    # Calculate deviations
    r_dev = (r_mean - overall_mean) / overall_mean if overall_mean > 0 else 0
    g_dev = (g_mean - overall_mean) / overall_mean if overall_mean > 0 else 0
    b_dev = (b_mean - overall_mean) / overall_mean if overall_mean > 0 else 0

    # Determine dominant channel
    max_dev = max(abs(r_dev), abs(g_dev), abs(b_dev))

    if max_dev < threshold:
        return ColorCastInfo(
            has_cast=False,
            cast_color=(0, 0, 0),
            cast_strength=0,
            dominant_channel="none",
            correction=(1.0, 1.0, 1.0)
        )

    # Determine cast color and dominant channel
    if abs(r_dev) == max_dev:
        dominant = "red" if r_dev > 0 else "cyan"
    elif abs(g_dev) == max_dev:
        dominant = "green" if g_dev > 0 else "magenta"
    else:
        dominant = "blue" if b_dev > 0 else "yellow"

    # Calculate correction multipliers
    r_correction = overall_mean / r_mean if r_mean > 0 else 1.0
    g_correction = overall_mean / g_mean if g_mean > 0 else 1.0
    b_correction = overall_mean / b_mean if b_mean > 0 else 1.0

    return ColorCastInfo(
        has_cast=True,
        cast_color=(float(r_dev), float(g_dev), float(b_dev)),
        cast_strength=float(max_dev),
        dominant_channel=dominant,
        correction=(float(r_correction), float(g_correction), float(b_correction))
    )


def remove_color_cast(
    frame_rgb: np.ndarray,
    cast_info: Optional[ColorCastInfo] = None,
    strength: float = 1.0
) -> np.ndarray:
    """
    Remove detected color cast from frame.

    Args:
        frame_rgb: Input frame
        cast_info: Pre-detected cast info (will detect if None)
        strength: Correction strength (0-1, where 1 is full correction)

    Returns:
        Corrected frame
    """
    if cast_info is None:
        cast_info = detect_color_cast(frame_rgb)

    if not cast_info.has_cast:
        return frame_rgb

    # Apply correction with adjustable strength
    r_mult = 1 + (cast_info.correction[0] - 1) * strength
    g_mult = 1 + (cast_info.correction[1] - 1) * strength
    b_mult = 1 + (cast_info.correction[2] - 1) * strength

    result = frame_rgb.copy()
    result[:, :, 0] *= r_mult
    result[:, :, 1] *= g_mult
    result[:, :, 2] *= b_mult

    return np.clip(result, 0, 1).astype(np.float32)


def detect_color_cast_histogram(frame_rgb: np.ndarray) -> ColorCastInfo:
    """
    Detect color cast using histogram analysis.

    Compares histogram peaks and distributions across channels.

    Args:
        frame_rgb: Input frame

    Returns:
        ColorCastInfo with detection results
    """
    # Calculate histograms for each channel
    hist_r, _ = np.histogram(frame_rgb[:, :, 0].flatten(), bins=256, range=(0, 1))
    hist_g, _ = np.histogram(frame_rgb[:, :, 1].flatten(), bins=256, range=(0, 1))
    hist_b, _ = np.histogram(frame_rgb[:, :, 2].flatten(), bins=256, range=(0, 1))

    # Find histogram peaks (mode)
    peak_r = np.argmax(hist_r) / 255
    peak_g = np.argmax(hist_g) / 255
    peak_b = np.argmax(hist_b) / 255

    # Calculate deviation from mean peak
    mean_peak = (peak_r + peak_g + peak_b) / 3

    r_dev = peak_r - mean_peak
    g_dev = peak_g - mean_peak
    b_dev = peak_b - mean_peak

    max_dev = max(abs(r_dev), abs(g_dev), abs(b_dev))

    threshold = 0.05
    if max_dev < threshold:
        return ColorCastInfo(
            has_cast=False,
            cast_color=(0, 0, 0),
            cast_strength=0,
            dominant_channel="none",
            correction=(1.0, 1.0, 1.0)
        )

    # Determine dominant
    if abs(r_dev) == max_dev:
        dominant = "red" if r_dev > 0 else "cyan"
    elif abs(g_dev) == max_dev:
        dominant = "green" if g_dev > 0 else "magenta"
    else:
        dominant = "blue" if b_dev > 0 else "yellow"

    # Calculate corrections
    r_correction = mean_peak / peak_r if peak_r > 0 else 1.0
    g_correction = mean_peak / peak_g if peak_g > 0 else 1.0
    b_correction = mean_peak / peak_b if peak_b > 0 else 1.0

    return ColorCastInfo(
        has_cast=True,
        cast_color=(float(r_dev), float(g_dev), float(b_dev)),
        cast_strength=float(max_dev),
        dominant_channel=dominant,
        correction=(float(r_correction), float(g_correction), float(b_correction))
    )


def analyze_neutral_regions(
    frame_rgb: np.ndarray,
    saturation_threshold: float = 0.1
) -> Dict[str, Any]:
    """
    Analyze supposedly neutral regions for color cast.

    Low-saturation pixels should be gray. Any color present
    indicates a color cast.

    Args:
        frame_rgb: Input frame
        saturation_threshold: Maximum saturation for "neutral"

    Returns:
        Dict with analysis results
    """
    # Convert to HSV
    frame_uint8 = (np.clip(frame_rgb, 0, 1) * 255).astype(np.uint8)
    hsv = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2HSV)

    saturation = hsv[:, :, 1] / 255.0

    # Find neutral pixels
    neutral_mask = saturation < saturation_threshold

    if np.sum(neutral_mask) < 100:
        return {
            'found_neutrals': False,
            'neutral_count': 0,
            'average_color': None,
            'color_deviation': None
        }

    # Extract neutral pixels
    neutral_pixels = frame_rgb[neutral_mask]

    # Average color of neutral pixels (should be gray)
    avg_r = np.mean(neutral_pixels[:, 0])
    avg_g = np.mean(neutral_pixels[:, 1])
    avg_b = np.mean(neutral_pixels[:, 2])

    # Deviation from true gray
    avg_all = (avg_r + avg_g + avg_b) / 3
    r_dev = avg_r - avg_all
    g_dev = avg_g - avg_all
    b_dev = avg_b - avg_all

    return {
        'found_neutrals': True,
        'neutral_count': int(np.sum(neutral_mask)),
        'average_color': (float(avg_r), float(avg_g), float(avg_b)),
        'color_deviation': (float(r_dev), float(g_dev), float(b_dev)),
        'max_deviation': float(max(abs(r_dev), abs(g_dev), abs(b_dev)))
    }


def correct_green_tint(
    frame_rgb: np.ndarray,
    strength: float = 0.5
) -> np.ndarray:
    """
    Correct common green/magenta tint from LED lights.

    Many modern LEDs have green spikes that create green tints.

    Args:
        frame_rgb: Input frame
        strength: Correction strength (0-1)

    Returns:
        Corrected frame
    """
    # Add magenta (reduce green) to counteract green tint
    result = frame_rgb.copy()
    result[:, :, 1] *= (1 - 0.1 * strength)
    return np.clip(result, 0, 1).astype(np.float32)


def correct_orange_sodium(
    frame_rgb: np.ndarray,
    strength: float = 0.5
) -> np.ndarray:
    """
    Correct orange tint from sodium vapor street lights.

    Common in urban twilight shots.

    Args:
        frame_rgb: Input frame
        strength: Correction strength (0-1)

    Returns:
        Corrected frame
    """
    # Reduce red/yellow, add blue
    result = frame_rgb.copy()
    result[:, :, 0] *= (1 - 0.15 * strength)  # Reduce red
    result[:, :, 2] *= (1 + 0.1 * strength)   # Add blue
    return np.clip(result, 0, 1).astype(np.float32)
