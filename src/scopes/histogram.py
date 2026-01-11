"""
Histogram Analysis and Display

Shows the distribution of pixel values across the tonal range.
Includes RGB channel histograms and luminance histogram.
"""

import numpy as np
from typing import Tuple, Optional
import cv2


def generate_histogram(
    frame_rgb: np.ndarray,
    output_width: int = 256,
    output_height: int = 128,
    mode: str = "rgb",
    logarithmic: bool = True
) -> np.ndarray:
    """
    Generate histogram visualization.

    Args:
        frame_rgb: Input frame as float32 0-1
        output_width: Output width
        output_height: Output height
        mode: "rgb", "luma", or "both"
        logarithmic: Use log scale for better visibility

    Returns:
        Histogram as uint8 RGB image
    """
    bins = min(output_width, 256)

    if mode == "luma":
        return _generate_luma_histogram(
            frame_rgb, output_width, output_height, logarithmic
        )
    elif mode == "rgb":
        return _generate_rgb_histogram(
            frame_rgb, output_width, output_height, logarithmic
        )
    else:  # both
        return _generate_combined_histogram(
            frame_rgb, output_width, output_height, logarithmic
        )


def _generate_luma_histogram(
    frame_rgb: np.ndarray,
    width: int,
    height: int,
    logarithmic: bool
) -> np.ndarray:
    """Generate luminance histogram."""
    # Calculate luminance
    luma = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    # Compute histogram
    hist, _ = np.histogram(luma.flatten(), bins=256, range=(0, 1))

    if logarithmic:
        hist = np.log1p(hist)

    # Normalize
    hist = hist / hist.max() if hist.max() > 0 else hist

    # Draw histogram
    result = np.zeros((height, width, 3), dtype=np.uint8)
    result = _draw_histogram_bars(result, hist, (128, 255, 128))  # Green

    return result


def _generate_rgb_histogram(
    frame_rgb: np.ndarray,
    width: int,
    height: int,
    logarithmic: bool
) -> np.ndarray:
    """Generate RGB channel histograms."""
    result = np.zeros((height, width, 3), dtype=np.uint8)

    # Calculate histograms
    hist_r, _ = np.histogram(frame_rgb[:, :, 0].flatten(), bins=256, range=(0, 1))
    hist_g, _ = np.histogram(frame_rgb[:, :, 1].flatten(), bins=256, range=(0, 1))
    hist_b, _ = np.histogram(frame_rgb[:, :, 2].flatten(), bins=256, range=(0, 1))

    if logarithmic:
        hist_r = np.log1p(hist_r)
        hist_g = np.log1p(hist_g)
        hist_b = np.log1p(hist_b)

    # Find max for normalization
    max_val = max(hist_r.max(), hist_g.max(), hist_b.max())
    if max_val > 0:
        hist_r = hist_r / max_val
        hist_g = hist_g / max_val
        hist_b = hist_b / max_val

    # Draw overlapped histograms
    result = _draw_histogram_line(result, hist_r, (255, 0, 0))    # Red
    result = _draw_histogram_line(result, hist_g, (0, 255, 0))    # Green
    result = _draw_histogram_line(result, hist_b, (0, 0, 255))    # Blue

    return result


def _generate_combined_histogram(
    frame_rgb: np.ndarray,
    width: int,
    height: int,
    logarithmic: bool
) -> np.ndarray:
    """Generate both RGB and luma histograms."""
    # Split height
    rgb_height = height * 2 // 3
    luma_height = height - rgb_height

    rgb_hist = _generate_rgb_histogram(frame_rgb, width, rgb_height, logarithmic)
    luma_hist = _generate_luma_histogram(frame_rgb, width, luma_height, logarithmic)

    # Stack vertically
    result = np.vstack([rgb_hist, luma_hist])

    return result


def _draw_histogram_bars(
    image: np.ndarray,
    histogram: np.ndarray,
    color: Tuple[int, int, int]
) -> np.ndarray:
    """Draw histogram as solid bars."""
    height, width = image.shape[:2]
    bins = len(histogram)

    # Resample histogram to output width
    x_scale = bins / width

    for x in range(width):
        bin_idx = min(int(x * x_scale), bins - 1)
        bar_height = int(histogram[bin_idx] * height)

        if bar_height > 0:
            image[height - bar_height:height, x] = color

    return image


def _draw_histogram_line(
    image: np.ndarray,
    histogram: np.ndarray,
    color: Tuple[int, int, int]
) -> np.ndarray:
    """Draw histogram as a line."""
    height, width = image.shape[:2]
    bins = len(histogram)

    # Resample histogram to output width
    x_scale = bins / width

    prev_y = height - 1
    for x in range(width):
        bin_idx = min(int(x * x_scale), bins - 1)
        y = height - 1 - int(histogram[bin_idx] * (height - 1))
        y = max(0, min(height - 1, y))

        # Draw line segment
        cv2.line(image, (max(0, x - 1), prev_y), (x, y), color, 1)
        prev_y = y

    return image


def analyze_histogram(frame_rgb: np.ndarray) -> dict:
    """
    Analyze frame using histogram data.

    Args:
        frame_rgb: Input frame

    Returns:
        Dict with histogram analysis
    """
    # Calculate luminance
    luma = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    hist, bins = np.histogram(luma.flatten(), bins=256, range=(0, 1))

    # Find histogram characteristics
    total = hist.sum()
    cumsum = np.cumsum(hist)

    # Find black and white points (where cumsum crosses thresholds)
    black_idx = np.searchsorted(cumsum, total * 0.01)
    white_idx = np.searchsorted(cumsum, total * 0.99)

    # Calculate distribution statistics
    mean_idx = np.average(np.arange(256), weights=hist)
    median_idx = np.searchsorted(cumsum, total * 0.5)

    # Check for clipping
    shadow_clipped = hist[:5].sum() / total > 0.01
    highlight_clipped = hist[-5:].sum() / total > 0.01

    # Check for gaps (unused tonal range)
    zero_runs = np.diff(np.where(hist > 0)[0])
    has_gaps = np.any(zero_runs > 10) if len(zero_runs) > 0 else False

    return {
        'black_point': black_idx / 255,
        'white_point': white_idx / 255,
        'mean': mean_idx / 255,
        'median': median_idx / 255,
        'shadow_clipped': shadow_clipped,
        'highlight_clipped': highlight_clipped,
        'has_tonal_gaps': has_gaps,
        'dynamic_range': (white_idx - black_idx) / 255,
    }


def detect_exposure_issues(frame_rgb: np.ndarray) -> dict:
    """
    Detect exposure problems using histogram analysis.

    Args:
        frame_rgb: Input frame

    Returns:
        Dict with exposure issue detection
    """
    analysis = analyze_histogram(frame_rgb)

    issues = []

    # Check for underexposure (histogram bunched to left)
    if analysis['mean'] < 0.35:
        issues.append('underexposed')

    # Check for overexposure (histogram bunched to right)
    if analysis['mean'] > 0.65:
        issues.append('overexposed')

    # Check for low contrast (narrow histogram)
    if analysis['dynamic_range'] < 0.5:
        issues.append('low_contrast')

    # Check for clipping
    if analysis['shadow_clipped']:
        issues.append('shadow_clipping')

    if analysis['highlight_clipped']:
        issues.append('highlight_clipping')

    return {
        'has_issues': len(issues) > 0,
        'issues': issues,
        'severity': len(issues) / 5,  # Normalize to 0-1
        'recommendation': _get_exposure_recommendation(issues),
    }


def _get_exposure_recommendation(issues: list) -> str:
    """Get correction recommendation based on issues."""
    if not issues:
        return "Exposure looks good"

    recommendations = []

    if 'underexposed' in issues:
        recommendations.append("Increase exposure")
    if 'overexposed' in issues:
        recommendations.append("Decrease exposure")
    if 'low_contrast' in issues:
        recommendations.append("Increase contrast")
    if 'shadow_clipping' in issues:
        recommendations.append("Lift shadows")
    if 'highlight_clipping' in issues:
        recommendations.append("Recover highlights")

    return "; ".join(recommendations)
