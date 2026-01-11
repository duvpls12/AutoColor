"""
Shot Matching Across Clips

Matches color and exposure between clips for visual consistency.

Use cases:
- Match all clips of a property to a hero shot
- Create consistent look across a video sequence
- Match drone footage to interior footage
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import numpy as np


@dataclass
class ShotCharacteristics:
    """Color and exposure characteristics of a shot."""
    # Exposure
    avg_luminance: float
    black_point: float
    white_point: float
    contrast: float

    # Color
    avg_rgb: Tuple[float, float, float]
    r_g_ratio: float
    b_g_ratio: float
    saturation: float

    # Histogram
    luminance_histogram: np.ndarray


@dataclass
class MatchCorrection:
    """Correction to match source to reference."""
    exposure_gain: float
    exposure_lift: float
    r_multiplier: float
    g_multiplier: float
    b_multiplier: float
    saturation_multiplier: float
    contrast_multiplier: float


def analyze_shot(frame_rgb: np.ndarray) -> ShotCharacteristics:
    """
    Analyze color and exposure characteristics of a frame.

    Args:
        frame_rgb: Representative frame (float32 0-1)

    Returns:
        ShotCharacteristics with analysis results
    """
    # Calculate luminance
    luma = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    # Exposure metrics
    avg_luminance = float(np.mean(luma))
    black_point = float(np.percentile(luma, 1))
    white_point = float(np.percentile(luma, 99))
    contrast = white_point - black_point

    # Color metrics
    avg_r = float(np.mean(frame_rgb[:, :, 0]))
    avg_g = float(np.mean(frame_rgb[:, :, 1]))
    avg_b = float(np.mean(frame_rgb[:, :, 2]))

    r_g_ratio = avg_r / max(avg_g, 0.001)
    b_g_ratio = avg_b / max(avg_g, 0.001)

    # Saturation (average distance from gray)
    gray = np.mean(frame_rgb, axis=2, keepdims=True)
    sat_map = np.sqrt(np.mean((frame_rgb - gray) ** 2, axis=2))
    saturation = float(np.mean(sat_map))

    # Histogram
    hist, _ = np.histogram(luma.flatten(), bins=256, range=(0, 1))

    return ShotCharacteristics(
        avg_luminance=avg_luminance,
        black_point=black_point,
        white_point=white_point,
        contrast=contrast,
        avg_rgb=(avg_r, avg_g, avg_b),
        r_g_ratio=r_g_ratio,
        b_g_ratio=b_g_ratio,
        saturation=saturation,
        luminance_histogram=hist
    )


def calculate_match_correction(
    source: ShotCharacteristics,
    reference: ShotCharacteristics
) -> MatchCorrection:
    """
    Calculate correction to match source to reference.

    Args:
        source: Characteristics of shot to correct
        reference: Target characteristics to match

    Returns:
        MatchCorrection with required adjustments
    """
    # Exposure matching
    # Match black and white points
    source_range = source.white_point - source.black_point
    ref_range = reference.white_point - reference.black_point

    if source_range > 0.01:
        exposure_gain = ref_range / source_range
    else:
        exposure_gain = 1.0

    exposure_lift = reference.black_point - (source.black_point * exposure_gain)

    # Clamp to reasonable range
    exposure_gain = np.clip(exposure_gain, 0.5, 2.0)
    exposure_lift = np.clip(exposure_lift, -0.2, 0.2)

    # Color matching
    # Match R/G and B/G ratios
    source_rg = source.r_g_ratio
    source_bg = source.b_g_ratio
    ref_rg = reference.r_g_ratio
    ref_bg = reference.b_g_ratio

    r_mult = ref_rg / source_rg if source_rg > 0 else 1.0
    b_mult = ref_bg / source_bg if source_bg > 0 else 1.0
    g_mult = 1.0  # Green is reference

    # Clamp color corrections
    r_mult = np.clip(r_mult, 0.7, 1.5)
    g_mult = np.clip(g_mult, 0.7, 1.5)
    b_mult = np.clip(b_mult, 0.7, 1.5)

    # Saturation matching
    if source.saturation > 0.001:
        sat_mult = reference.saturation / source.saturation
    else:
        sat_mult = 1.0
    sat_mult = np.clip(sat_mult, 0.5, 2.0)

    # Contrast matching
    if source.contrast > 0.01:
        contrast_mult = reference.contrast / source.contrast
    else:
        contrast_mult = 1.0
    contrast_mult = np.clip(contrast_mult, 0.5, 2.0)

    return MatchCorrection(
        exposure_gain=float(exposure_gain),
        exposure_lift=float(exposure_lift),
        r_multiplier=float(r_mult),
        g_multiplier=float(g_mult),
        b_multiplier=float(b_mult),
        saturation_multiplier=float(sat_mult),
        contrast_multiplier=float(contrast_mult)
    )


def apply_match_correction(
    frame_rgb: np.ndarray,
    correction: MatchCorrection,
    strength: float = 1.0
) -> np.ndarray:
    """
    Apply match correction to a frame.

    Args:
        frame_rgb: Input frame
        correction: Match correction parameters
        strength: Application strength (0-1)

    Returns:
        Corrected frame
    """
    result = frame_rgb.copy()

    # Interpolate corrections based on strength
    exp_gain = 1 + (correction.exposure_gain - 1) * strength
    exp_lift = correction.exposure_lift * strength
    r_mult = 1 + (correction.r_multiplier - 1) * strength
    g_mult = 1 + (correction.g_multiplier - 1) * strength
    b_mult = 1 + (correction.b_multiplier - 1) * strength

    # Apply exposure
    result = result * exp_gain + exp_lift

    # Apply color
    result[:, :, 0] *= r_mult
    result[:, :, 1] *= g_mult
    result[:, :, 2] *= b_mult

    # Apply saturation
    if correction.saturation_multiplier != 1.0:
        sat_mult = 1 + (correction.saturation_multiplier - 1) * strength
        luma = (
            0.2126 * result[:, :, 0] +
            0.7152 * result[:, :, 1] +
            0.0722 * result[:, :, 2]
        )
        luma_3ch = np.stack([luma, luma, luma], axis=-1)
        result = luma_3ch + (result - luma_3ch) * sat_mult

    # Apply contrast
    if correction.contrast_multiplier != 1.0:
        contrast_mult = 1 + (correction.contrast_multiplier - 1) * strength
        result = 0.5 + (result - 0.5) * contrast_mult

    return np.clip(result, 0, 1).astype(np.float32)


def histogram_matching(
    source: np.ndarray,
    reference: np.ndarray
) -> np.ndarray:
    """
    Match source histogram to reference using histogram specification.

    More precise than simple gain/lift matching but can produce
    artifacts in some cases.

    Args:
        source: Source frame to adjust
        reference: Reference frame to match

    Returns:
        Matched frame
    """
    result = np.zeros_like(source)

    for c in range(3):
        # Get histograms
        src_hist, bins = np.histogram(
            source[:, :, c].flatten(), bins=256, range=(0, 1)
        )
        ref_hist, _ = np.histogram(
            reference[:, :, c].flatten(), bins=256, range=(0, 1)
        )

        # Calculate CDFs
        src_cdf = np.cumsum(src_hist).astype(float)
        src_cdf /= src_cdf[-1]

        ref_cdf = np.cumsum(ref_hist).astype(float)
        ref_cdf /= ref_cdf[-1]

        # Create mapping
        lookup = np.zeros(256)
        for i in range(256):
            j = 0
            while j < 255 and ref_cdf[j] < src_cdf[i]:
                j += 1
            lookup[i] = j / 255.0

        # Apply mapping
        src_indices = (source[:, :, c] * 255).astype(np.int32)
        src_indices = np.clip(src_indices, 0, 255)
        result[:, :, c] = lookup[src_indices]

    return result.astype(np.float32)


def match_shots_in_sequence(
    frames: List[np.ndarray],
    reference_index: int = 0,
    strength: float = 0.8
) -> List[np.ndarray]:
    """
    Match all frames in a sequence to a reference frame.

    Args:
        frames: List of frames
        reference_index: Index of reference frame
        strength: Match strength (0-1)

    Returns:
        List of matched frames
    """
    if not frames:
        return []

    reference = frames[reference_index]
    ref_characteristics = analyze_shot(reference)

    results = []

    for i, frame in enumerate(frames):
        if i == reference_index:
            results.append(frame)
            continue

        source_characteristics = analyze_shot(frame)
        correction = calculate_match_correction(
            source_characteristics, ref_characteristics
        )
        matched = apply_match_correction(frame, correction, strength)
        results.append(matched)

    return results


def calculate_similarity_score(
    frame1: np.ndarray,
    frame2: np.ndarray
) -> float:
    """
    Calculate similarity score between two frames.

    Higher score = more similar in color and exposure.

    Args:
        frame1: First frame
        frame2: Second frame

    Returns:
        Similarity score (0-1)
    """
    char1 = analyze_shot(frame1)
    char2 = analyze_shot(frame2)

    # Exposure similarity
    luma_diff = abs(char1.avg_luminance - char2.avg_luminance)
    exp_sim = 1 - min(luma_diff * 2, 1)

    # Color similarity
    rgb_diff = (
        abs(char1.avg_rgb[0] - char2.avg_rgb[0]) +
        abs(char1.avg_rgb[1] - char2.avg_rgb[1]) +
        abs(char1.avg_rgb[2] - char2.avg_rgb[2])
    ) / 3
    color_sim = 1 - min(rgb_diff * 2, 1)

    # Histogram similarity (correlation)
    hist_corr = np.corrcoef(
        char1.luminance_histogram.flatten(),
        char2.luminance_histogram.flatten()
    )[0, 1]
    hist_sim = (hist_corr + 1) / 2  # Map -1..1 to 0..1

    # Combined score
    return (exp_sim * 0.3 + color_sim * 0.4 + hist_sim * 0.3)
