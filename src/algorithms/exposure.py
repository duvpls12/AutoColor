"""
Automatic Exposure Correction

Real estate specific targets:
- Black point: 5-10 IRE (preserve shadow detail)
- White point: 85-95 IRE (avoid clipping)
- Middle gray: 50-55 IRE

Algorithms:
1. Histogram stretch to targets
2. Percentile-based (avoid outlier influence)
3. Zone-based (different targets for interior vs window)
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Optional

import numpy as np


@dataclass
class ExposureCorrection:
    """Exposure correction parameters."""
    gain: float           # Multiplier for linear light
    lift: float           # Offset added after gain
    gamma: float          # Power curve adjustment (1.0 = none)
    highlight_recovery: float  # Rolloff for highlights
    shadow_lift: float    # Additional shadow boost


@dataclass
class ExposureAnalysis:
    """Detailed exposure analysis results."""
    current_black: float      # 1st percentile luminance
    current_white: float      # 99th percentile luminance
    current_midgray: float    # Median luminance
    histogram: np.ndarray     # 256-bin histogram
    clipped_highlights_pct: float  # % pixels at max
    crushed_blacks_pct: float      # % pixels at min
    dynamic_range_stops: float     # log2(white/black)
    exposure_bias: float           # Stops over/under


# Real estate target values (normalized 0-1)
TARGET_BLACK = 0.05   # 5 IRE
TARGET_WHITE = 0.90   # 90 IRE
TARGET_MIDGRAY = 0.50  # 50 IRE


def analyze_exposure(frame_linear: np.ndarray) -> ExposureAnalysis:
    """
    Analyze current exposure state of frame.

    Args:
        frame_linear: Linear RGB frame, float32 0-1

    Returns:
        ExposureAnalysis with detailed measurements
    """
    # Calculate luminance (BT.709)
    luma = (
        0.2126 * frame_linear[:, :, 0] +
        0.7152 * frame_linear[:, :, 1] +
        0.0722 * frame_linear[:, :, 2]
    )

    # Percentile-based black and white points
    current_black = float(np.percentile(luma, 1))
    current_white = float(np.percentile(luma, 99))
    current_mid = float(np.median(luma))

    # Histogram
    hist, _ = np.histogram(luma.flatten(), bins=256, range=(0, 1))

    # Clipping analysis
    clipped = float(np.sum(luma >= 0.99) / luma.size * 100)
    crushed = float(np.sum(luma <= 0.01) / luma.size * 100)

    # Dynamic range in stops
    dr = np.log2(max(current_white, 0.001) / max(current_black, 0.001))

    # Exposure bias (stops from ideal mid-gray)
    if current_mid > 0:
        exposure_bias = np.log2(current_mid / TARGET_MIDGRAY)
    else:
        exposure_bias = -10.0  # Very underexposed

    return ExposureAnalysis(
        current_black=current_black,
        current_white=current_white,
        current_midgray=current_mid,
        histogram=hist,
        clipped_highlights_pct=clipped,
        crushed_blacks_pct=crushed,
        dynamic_range_stops=float(dr),
        exposure_bias=float(exposure_bias)
    )


def calculate_exposure_correction(
    frame_linear: np.ndarray,
    target_black: float = TARGET_BLACK,
    target_white: float = TARGET_WHITE,
    protect_highlights: bool = True
) -> ExposureCorrection:
    """
    Calculate exposure correction to hit target IRE values.

    Uses lift/gain model:
    output = input * gain + lift

    Solves for:
    target_black = current_black * gain + lift
    target_white = current_white * gain + lift

    Args:
        frame_linear: Linear RGB frame
        target_black: Target black point (0-1)
        target_white: Target white point (0-1)
        protect_highlights: Enable highlight recovery

    Returns:
        ExposureCorrection with calculated parameters
    """
    analysis = analyze_exposure(frame_linear)

    current_black = analysis.current_black
    current_white = analysis.current_white

    # Avoid division by zero
    if current_white - current_black < 0.01:
        return ExposureCorrection(
            gain=1.0,
            lift=0.0,
            gamma=1.0,
            highlight_recovery=0.0,
            shadow_lift=0.0
        )

    # Solve linear system
    gain = (target_white - target_black) / (current_white - current_black)
    lift = target_black - (current_black * gain)

    # Clamp gain to reasonable range
    gain = np.clip(gain, 0.5, 3.0)

    # Enable highlight recovery if clipping detected
    highlight_recovery = 0.0
    if protect_highlights and analysis.clipped_highlights_pct > 1.0:
        highlight_recovery = min(analysis.clipped_highlights_pct / 10, 0.5)

    # Shadow lift for crushed blacks
    shadow_lift = 0.0
    if analysis.crushed_blacks_pct > 5.0:
        shadow_lift = 0.02

    return ExposureCorrection(
        gain=float(gain),
        lift=float(lift),
        gamma=1.0,
        highlight_recovery=highlight_recovery,
        shadow_lift=shadow_lift
    )


def calculate_auto_exposure(
    frame_linear: np.ndarray,
    mode: str = "balanced"
) -> ExposureCorrection:
    """
    Calculate exposure correction using various strategies.

    Args:
        frame_linear: Linear RGB frame
        mode: Exposure mode
            - "balanced": Standard real estate targets
            - "bright": Prioritize bright, airy look
            - "dramatic": Higher contrast, deeper blacks
            - "preserve": Minimal correction

    Returns:
        ExposureCorrection for selected mode
    """
    if mode == "balanced":
        return calculate_exposure_correction(
            frame_linear,
            target_black=0.05,
            target_white=0.90
        )
    elif mode == "bright":
        return calculate_exposure_correction(
            frame_linear,
            target_black=0.08,
            target_white=0.95
        )
    elif mode == "dramatic":
        return calculate_exposure_correction(
            frame_linear,
            target_black=0.02,
            target_white=0.88
        )
    elif mode == "preserve":
        # Minimal correction - just fix clipping
        analysis = analyze_exposure(frame_linear)
        gain = 1.0
        lift = 0.0

        if analysis.clipped_highlights_pct > 5:
            gain = 0.95
        if analysis.crushed_blacks_pct > 5:
            lift = 0.02

        return ExposureCorrection(
            gain=gain,
            lift=lift,
            gamma=1.0,
            highlight_recovery=0.2 if analysis.clipped_highlights_pct > 2 else 0.0,
            shadow_lift=0.0
        )
    else:
        # Default to balanced
        return calculate_exposure_correction(frame_linear)


def apply_exposure_correction(
    frame_linear: np.ndarray,
    correction: ExposureCorrection
) -> np.ndarray:
    """
    Apply exposure correction with optional highlight rolloff.

    Args:
        frame_linear: Linear RGB frame
        correction: ExposureCorrection parameters

    Returns:
        Corrected frame
    """
    result = frame_linear.copy()

    # Apply lift and gain
    result = result * correction.gain + correction.lift

    # Apply shadow lift
    if correction.shadow_lift > 0:
        shadow_mask = result < 0.1
        result = np.where(shadow_mask, result + correction.shadow_lift, result)

    # Apply gamma if not 1.0
    if correction.gamma != 1.0:
        result = np.power(np.clip(result, 0, None), correction.gamma)

    # Soft highlight recovery (shoulder rolloff)
    if correction.highlight_recovery > 0:
        threshold = 0.85
        mask = result > threshold
        # Soft rolloff above threshold
        compressed = threshold + (result - threshold) * (1 - correction.highlight_recovery)
        result = np.where(mask, compressed, result)

    return np.clip(result, 0, 1).astype(np.float32)


def match_exposure(
    source_frame: np.ndarray,
    reference_frame: np.ndarray
) -> ExposureCorrection:
    """
    Calculate correction to match source exposure to reference.

    Useful for shot matching across clips.

    Args:
        source_frame: Frame to correct
        reference_frame: Target exposure reference

    Returns:
        ExposureCorrection to match source to reference
    """
    source_analysis = analyze_exposure(source_frame)
    ref_analysis = analyze_exposure(reference_frame)

    # Match black and white points
    current_black = source_analysis.current_black
    current_white = source_analysis.current_white
    target_black = ref_analysis.current_black
    target_white = ref_analysis.current_white

    # Avoid division by zero
    if current_white - current_black < 0.01:
        return ExposureCorrection(1.0, 0.0, 1.0, 0.0, 0.0)

    gain = (target_white - target_black) / (current_white - current_black)
    lift = target_black - (current_black * gain)

    gain = np.clip(gain, 0.5, 3.0)

    return ExposureCorrection(
        gain=float(gain),
        lift=float(lift),
        gamma=1.0,
        highlight_recovery=0.0,
        shadow_lift=0.0
    )


def apply_stops_adjustment(
    frame_linear: np.ndarray,
    stops: float
) -> np.ndarray:
    """
    Apply exposure adjustment in stops (EV).

    Args:
        frame_linear: Linear RGB frame
        stops: Exposure adjustment (-3 to +3 typical)

    Returns:
        Adjusted frame
    """
    multiplier = np.power(2.0, stops)
    return np.clip(frame_linear * multiplier, 0, 1).astype(np.float32)


def auto_levels(
    frame_linear: np.ndarray,
    black_clip: float = 0.01,
    white_clip: float = 0.01
) -> np.ndarray:
    """
    Automatic levels adjustment (histogram stretch).

    Args:
        frame_linear: Linear RGB frame
        black_clip: Percentage of pixels to clip at black
        white_clip: Percentage of pixels to clip at white

    Returns:
        Levels-adjusted frame
    """
    result = frame_linear.copy()

    for c in range(3):
        channel = result[:, :, c].flatten()

        # Find clip points
        black_point = np.percentile(channel, black_clip * 100)
        white_point = np.percentile(channel, 100 - white_clip * 100)

        # Stretch histogram
        if white_point > black_point:
            result[:, :, c] = (result[:, :, c] - black_point) / (white_point - black_point)

    return np.clip(result, 0, 1).astype(np.float32)
