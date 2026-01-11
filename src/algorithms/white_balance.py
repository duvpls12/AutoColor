"""
White Balance Detection and Correction

Multiple algorithms for different scenarios:
1. Brightest Neutral - Best for real estate (white walls/ceilings)
2. Gray World - Fallback for scenes without clear neutrals
3. User Picker - Manual white point selection
4. Multi-Zone - For mixed lighting scenes

Real estate specific:
- Prioritize finding white walls, ceilings, trim
- Filter out specular highlights (not true white)
- Handle multiple color temperature zones
"""

from dataclasses import dataclass
from typing import Tuple, Optional, List

import numpy as np
import cv2


@dataclass
class WhiteBalanceCorrection:
    """White balance correction parameters."""
    r_multiplier: float
    g_multiplier: float
    b_multiplier: float
    detected_color_temp: Optional[int]  # Kelvin
    confidence: float
    method_used: str


@dataclass
class WhiteBalanceZone:
    """White balance for a specific zone of the image."""
    correction: WhiteBalanceCorrection
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    zone_type: str  # "window", "interior", "mixed"


def detect_brightest_neutral(
    frame_rgb: np.ndarray,
    saturation_threshold: float = 0.15,
    brightness_threshold: float = 0.7,
    exclude_specular: bool = True
) -> WhiteBalanceCorrection:
    """
    Find white balance from brightest low-saturation pixels.

    Best algorithm for real estate footage with white walls/ceilings.

    Algorithm:
    1. Convert to HSV
    2. Create mask of pixels with:
       - Saturation < threshold (near-neutral)
       - Value > threshold (bright)
    3. From masked pixels, take 95th percentile (avoid specular)
    4. Calculate multipliers to make that reference white

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        saturation_threshold: Max saturation for "neutral" (0.15 = 15%)
        brightness_threshold: Min brightness to consider (0.7 = 70%)
        exclude_specular: Whether to exclude specular highlights

    Returns:
        WhiteBalanceCorrection with RGB multipliers
    """
    # Convert to 8-bit for OpenCV
    frame_uint8 = (np.clip(frame_rgb, 0, 1) * 255).astype(np.uint8)
    hsv = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2HSV)

    saturation = hsv[:, :, 1] / 255.0
    value = hsv[:, :, 2] / 255.0

    # Find neutral bright pixels
    neutral_mask = (saturation < saturation_threshold) & (value > brightness_threshold)

    # Exclude very small regions (likely noise)
    if np.sum(neutral_mask) < 100:
        # Fallback to gray world if insufficient neutrals
        return gray_world_correction(frame_rgb)

    # Extract neutral pixels from original float image
    neutral_pixels = frame_rgb[neutral_mask]

    # Use percentile to avoid specular highlights
    percentile = 95 if exclude_specular else 99
    r_ref = np.percentile(neutral_pixels[:, 0], percentile)
    g_ref = np.percentile(neutral_pixels[:, 1], percentile)
    b_ref = np.percentile(neutral_pixels[:, 2], percentile)

    # Calculate correction to make reference white
    max_ref = max(r_ref, g_ref, b_ref)

    # Avoid division by zero
    r_mult = max_ref / max(r_ref, 0.001)
    g_mult = max_ref / max(g_ref, 0.001)
    b_mult = max_ref / max(b_ref, 0.001)

    # Limit extreme corrections
    r_mult = np.clip(r_mult, 0.5, 2.0)
    g_mult = np.clip(g_mult, 0.5, 2.0)
    b_mult = np.clip(b_mult, 0.5, 2.0)

    # Estimate color temperature from correction
    color_temp = estimate_color_temp_from_correction(r_mult, g_mult, b_mult)

    # Calculate confidence based on number of neutral pixels
    confidence = min(np.sum(neutral_mask) / 10000, 1.0)

    return WhiteBalanceCorrection(
        r_multiplier=float(r_mult),
        g_multiplier=float(g_mult),
        b_multiplier=float(b_mult),
        detected_color_temp=color_temp,
        confidence=confidence,
        method_used="brightest_neutral"
    )


def gray_world_correction(frame_rgb: np.ndarray) -> WhiteBalanceCorrection:
    """
    Gray World assumption: average of image should be neutral gray.

    Fallback when no clear neutral reference exists.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB

    Returns:
        WhiteBalanceCorrection with RGB multipliers
    """
    avg_r = np.mean(frame_rgb[:, :, 0])
    avg_g = np.mean(frame_rgb[:, :, 1])
    avg_b = np.mean(frame_rgb[:, :, 2])

    avg_all = (avg_r + avg_g + avg_b) / 3

    r_mult = avg_all / max(avg_r, 0.001)
    g_mult = avg_all / max(avg_g, 0.001)
    b_mult = avg_all / max(avg_b, 0.001)

    return WhiteBalanceCorrection(
        r_multiplier=float(r_mult),
        g_multiplier=float(g_mult),
        b_multiplier=float(b_mult),
        detected_color_temp=None,
        confidence=0.5,  # Lower confidence for gray world
        method_used="gray_world"
    )


def pick_white_balance(
    frame_rgb: np.ndarray,
    x: int,
    y: int,
    sample_radius: int = 5
) -> WhiteBalanceCorrection:
    """
    Manual white balance from user-selected point.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        x, y: Pixel coordinates of white/neutral reference
        sample_radius: Radius around point to sample

    Returns:
        WhiteBalanceCorrection based on selected point
    """
    h, w = frame_rgb.shape[:2]

    # Clamp coordinates
    x = max(sample_radius, min(x, w - sample_radius - 1))
    y = max(sample_radius, min(y, h - sample_radius - 1))

    # Extract sample region
    sample = frame_rgb[
        y - sample_radius:y + sample_radius + 1,
        x - sample_radius:x + sample_radius + 1
    ]

    # Calculate average color in sample
    avg_r = np.mean(sample[:, :, 0])
    avg_g = np.mean(sample[:, :, 1])
    avg_b = np.mean(sample[:, :, 2])

    # Calculate correction to make sample white
    max_val = max(avg_r, avg_g, avg_b)

    r_mult = max_val / max(avg_r, 0.001)
    g_mult = max_val / max(avg_g, 0.001)
    b_mult = max_val / max(avg_b, 0.001)

    color_temp = estimate_color_temp_from_correction(r_mult, g_mult, b_mult)

    return WhiteBalanceCorrection(
        r_multiplier=float(r_mult),
        g_multiplier=float(g_mult),
        b_multiplier=float(b_mult),
        detected_color_temp=color_temp,
        confidence=1.0,  # User-selected is always confident
        method_used="user_picker"
    )


def multi_zone_white_balance(
    frame_rgb: np.ndarray,
    num_zones: Tuple[int, int] = (2, 2)
) -> List[WhiteBalanceZone]:
    """
    Analyze frame in zones for mixed lighting scenarios.

    Returns per-zone corrections that can be blended.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        num_zones: Grid dimensions (rows, cols)

    Returns:
        List of WhiteBalanceZone with per-zone corrections
    """
    h, w = frame_rgb.shape[:2]
    rows, cols = num_zones

    zone_h = h // rows
    zone_w = w // cols

    zones = []

    for row in range(rows):
        for col in range(cols):
            # Extract zone
            y1 = row * zone_h
            y2 = (row + 1) * zone_h if row < rows - 1 else h
            x1 = col * zone_w
            x2 = (col + 1) * zone_w if col < cols - 1 else w

            zone_frame = frame_rgb[y1:y2, x1:x2]

            # Detect white balance for this zone
            correction = detect_brightest_neutral(zone_frame)

            # Classify zone type based on brightness
            avg_brightness = np.mean(zone_frame)
            if avg_brightness > 0.7:
                zone_type = "window"
            elif avg_brightness < 0.3:
                zone_type = "shadow"
            else:
                zone_type = "interior"

            zones.append(WhiteBalanceZone(
                correction=correction,
                bbox=(x1, y1, x2 - x1, y2 - y1),
                zone_type=zone_type
            ))

    return zones


def blend_zone_corrections(
    frame_rgb: np.ndarray,
    zones: List[WhiteBalanceZone],
    blend_feather: int = 50
) -> np.ndarray:
    """
    Apply zone-based white balance with smooth blending.

    Args:
        frame_rgb: Input frame
        zones: List of zone corrections
        blend_feather: Pixels of feathering between zones

    Returns:
        Corrected frame with blended zones
    """
    h, w = frame_rgb.shape[:2]
    result = np.zeros_like(frame_rgb)
    weight_sum = np.zeros((h, w), dtype=np.float32)

    for zone in zones:
        x, y, zone_w, zone_h = zone.bbox

        # Create weight mask for this zone
        mask = np.zeros((h, w), dtype=np.float32)
        mask[y:y + zone_h, x:x + zone_w] = 1.0

        # Feather the edges
        if blend_feather > 0:
            mask = cv2.GaussianBlur(mask, (0, 0), blend_feather)

        # Apply correction to zone
        corrected = apply_white_balance(frame_rgb, zone.correction)

        # Accumulate weighted result
        mask_3ch = mask[:, :, np.newaxis]
        result += corrected * mask_3ch
        weight_sum += mask

    # Normalize by total weight
    weight_sum = np.maximum(weight_sum, 0.001)[:, :, np.newaxis]
    result = result / weight_sum

    return np.clip(result, 0, 1).astype(np.float32)


def estimate_color_temp_from_correction(
    r_mult: float,
    g_mult: float,
    b_mult: float
) -> int:
    """
    Estimate original color temperature based on required correction.

    If we need to add blue (b_mult > 1), source was warm (low K).
    If we need to add red (r_mult > 1), source was cool (high K).

    Args:
        r_mult, g_mult, b_mult: RGB multipliers

    Returns:
        Approximate Kelvin value
    """
    # Simplified estimation based on R/B ratio
    rb_ratio = r_mult / max(b_mult, 0.001)

    if rb_ratio > 1.2:
        # Need to add red, so source was cool
        return 7000 + int((rb_ratio - 1.2) * 2000)
    elif rb_ratio < 0.8:
        # Need to add blue, so source was warm
        return 3200 - int((0.8 - rb_ratio) * 1000)
    else:
        # Near neutral
        return 5600


def apply_white_balance(
    frame_rgb: np.ndarray,
    correction: WhiteBalanceCorrection
) -> np.ndarray:
    """
    Apply white balance correction to frame.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        correction: WhiteBalanceCorrection with multipliers

    Returns:
        Corrected frame
    """
    result = frame_rgb.copy()
    result[:, :, 0] *= correction.r_multiplier
    result[:, :, 1] *= correction.g_multiplier
    result[:, :, 2] *= correction.b_multiplier
    return np.clip(result, 0, 1).astype(np.float32)


def convert_kelvin_to_multipliers(kelvin: int) -> Tuple[float, float, float]:
    """
    Convert color temperature to RGB multipliers.

    Based on Tanner Helland's approximation algorithm.

    Args:
        kelvin: Color temperature in Kelvin (1000-40000)

    Returns:
        Tuple of (R, G, B) multipliers normalized to max = 1
    """
    temp = kelvin / 100.0

    # Calculate RGB values
    if temp <= 66:
        r = 255
    else:
        r = temp - 60
        r = 329.698727446 * (r ** -0.1332047592)
        r = max(0, min(255, r))

    if temp <= 66:
        g = temp
        g = 99.4708025861 * np.log(g) - 161.1195681661
        g = max(0, min(255, g))
    else:
        g = temp - 60
        g = 288.1221695283 * (g ** -0.0755148492)
        g = max(0, min(255, g))

    if temp >= 66:
        b = 255
    elif temp <= 19:
        b = 0
    else:
        b = temp - 10
        b = 138.5177312231 * np.log(b) - 305.0447927307
        b = max(0, min(255, b))

    # Normalize so max is 1.0
    max_val = max(r, g, b)
    return (r / max_val, g / max_val, b / max_val)


def create_temperature_correction(
    source_kelvin: int,
    target_kelvin: int = 5600
) -> WhiteBalanceCorrection:
    """
    Create correction to shift from one color temperature to another.

    Args:
        source_kelvin: Original color temperature
        target_kelvin: Desired color temperature (default: daylight)

    Returns:
        WhiteBalanceCorrection to apply the shift
    """
    source_rgb = convert_kelvin_to_multipliers(source_kelvin)
    target_rgb = convert_kelvin_to_multipliers(target_kelvin)

    # Calculate multipliers to go from source to target
    r_mult = target_rgb[0] / source_rgb[0]
    g_mult = target_rgb[1] / source_rgb[1]
    b_mult = target_rgb[2] / source_rgb[2]

    return WhiteBalanceCorrection(
        r_multiplier=r_mult,
        g_multiplier=g_mult,
        b_multiplier=b_mult,
        detected_color_temp=source_kelvin,
        confidence=1.0,
        method_used="temperature_shift"
    )
