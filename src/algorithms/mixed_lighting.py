"""
Mixed Lighting Analysis

Real estate interiors often have multiple light sources
with different color temperatures:
- Daylight through windows (~5600K)
- Tungsten fixtures (~3200K)
- LED lights (variable, often with green spikes)
- Fluorescent (often with magenta/green tints)

This module analyzes and corrects mixed lighting scenarios.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import cv2


@dataclass
class LightingZone:
    """A zone with consistent lighting characteristics."""
    mask: np.ndarray               # Binary mask
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    estimated_color_temp: int      # Kelvin estimate
    dominant_color: str            # "daylight", "tungsten", "led", "fluorescent"
    confidence: float
    correction_multipliers: Tuple[float, float, float]  # RGB


@dataclass
class MixedLightingAnalysis:
    """Complete analysis of mixed lighting in frame."""
    zones: List[LightingZone]
    has_mixed_lighting: bool
    temperature_range: Tuple[int, int]  # Min, max Kelvin
    recommended_approach: str  # "global", "zoned", "split"


def analyze_mixed_lighting(
    frame_rgb: np.ndarray,
    grid_size: Tuple[int, int] = (4, 4)
) -> MixedLightingAnalysis:
    """
    Analyze frame for mixed lighting conditions.

    Divides frame into grid and analyzes color temperature
    of each region to detect mixed lighting scenarios.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        grid_size: Analysis grid dimensions (rows, cols)

    Returns:
        MixedLightingAnalysis with detected zones
    """
    h, w = frame_rgb.shape[:2]
    rows, cols = grid_size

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

            # Analyze zone
            zone_info = _analyze_zone(zone_frame, (x1, y1, x2 - x1, y2 - y1))
            if zone_info:
                zones.append(zone_info)

    # Determine if mixed lighting exists
    if len(zones) < 2:
        return MixedLightingAnalysis(
            zones=zones,
            has_mixed_lighting=False,
            temperature_range=(5600, 5600),
            recommended_approach="global"
        )

    temps = [z.estimated_color_temp for z in zones if z.estimated_color_temp > 0]
    if not temps:
        temps = [5600]

    min_temp = min(temps)
    max_temp = max(temps)
    temp_diff = max_temp - min_temp

    # Determine if significant mixed lighting
    has_mixed = temp_diff > 1000  # >1000K difference

    # Recommend approach
    if temp_diff < 500:
        approach = "global"
    elif temp_diff < 2000:
        approach = "zoned"
    else:
        approach = "split"

    return MixedLightingAnalysis(
        zones=zones,
        has_mixed_lighting=has_mixed,
        temperature_range=(min_temp, max_temp),
        recommended_approach=approach
    )


def _analyze_zone(
    zone_rgb: np.ndarray,
    bbox: Tuple[int, int, int, int]
) -> Optional[LightingZone]:
    """Analyze a single zone for lighting characteristics."""
    # Skip very dark zones
    avg_brightness = np.mean(zone_rgb)
    if avg_brightness < 0.1:
        return None

    # Calculate average color
    avg_r = np.mean(zone_rgb[:, :, 0])
    avg_g = np.mean(zone_rgb[:, :, 1])
    avg_b = np.mean(zone_rgb[:, :, 2])

    # Estimate color temperature from R/B ratio
    rb_ratio = avg_r / max(avg_b, 0.001)

    if rb_ratio > 1.3:
        color_temp = 3200  # Tungsten-like
        dominant = "tungsten"
    elif rb_ratio > 1.1:
        color_temp = 4000  # Warm LED
        dominant = "led"
    elif rb_ratio > 0.9:
        color_temp = 5600  # Daylight
        dominant = "daylight"
    elif rb_ratio > 0.7:
        color_temp = 7000  # Cool daylight
        dominant = "daylight"
    else:
        color_temp = 9000  # Very cool
        dominant = "daylight"

    # Check for green spike (LED/fluorescent)
    rg_ratio = avg_r / max(avg_g, 0.001)
    bg_ratio = avg_b / max(avg_g, 0.001)

    if rg_ratio < 0.9 and bg_ratio < 0.9:
        dominant = "led"  # Green spike indicates LED

    # Calculate correction to neutral
    avg_all = (avg_r + avg_g + avg_b) / 3
    correction = (
        avg_all / max(avg_r, 0.001),
        avg_all / max(avg_g, 0.001),
        avg_all / max(avg_b, 0.001)
    )

    # Create mask for this zone
    mask = np.ones((zone_rgb.shape[0], zone_rgb.shape[1]), dtype=np.uint8)

    return LightingZone(
        mask=mask,
        bbox=bbox,
        estimated_color_temp=color_temp,
        dominant_color=dominant,
        confidence=0.8 if avg_brightness > 0.3 else 0.5,
        correction_multipliers=correction
    )


def apply_zoned_correction(
    frame_rgb: np.ndarray,
    analysis: MixedLightingAnalysis,
    target_temp: int = 5600,
    blend_radius: int = 50
) -> np.ndarray:
    """
    Apply zone-based color correction for mixed lighting.

    Args:
        frame_rgb: Input frame
        analysis: Mixed lighting analysis results
        target_temp: Target color temperature
        blend_radius: Blend radius between zones in pixels

    Returns:
        Corrected frame
    """
    if not analysis.zones:
        return frame_rgb

    h, w = frame_rgb.shape[:2]
    result = np.zeros_like(frame_rgb)
    weight_sum = np.zeros((h, w), dtype=np.float32)

    for zone in analysis.zones:
        x, y, zw, zh = zone.bbox

        # Create weight mask for this zone
        mask = np.zeros((h, w), dtype=np.float32)
        mask[y:y + zh, x:x + zw] = 1.0

        # Feather edges
        if blend_radius > 0:
            mask = cv2.GaussianBlur(mask, (0, 0), blend_radius)

        # Apply zone correction
        r_mult, g_mult, b_mult = zone.correction_multipliers

        corrected = frame_rgb.copy()
        corrected[:, :, 0] *= r_mult
        corrected[:, :, 1] *= g_mult
        corrected[:, :, 2] *= b_mult

        # Accumulate
        mask_3ch = mask[:, :, np.newaxis]
        result += corrected * mask_3ch
        weight_sum += mask

    # Normalize
    weight_sum = np.maximum(weight_sum, 0.001)[:, :, np.newaxis]
    result = result / weight_sum

    return np.clip(result, 0, 1).astype(np.float32)


def detect_light_sources(
    frame_rgb: np.ndarray,
    brightness_threshold: float = 0.95
) -> List[Dict]:
    """
    Detect individual light sources in frame.

    Identifies bright spots that are likely actual light sources
    (not just bright surfaces).

    Args:
        frame_rgb: Input frame
        brightness_threshold: Threshold for light source detection

    Returns:
        List of light source info dicts
    """
    # Calculate luminance
    luma = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    # Threshold very bright regions
    bright_mask = (luma > brightness_threshold).astype(np.uint8)

    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bright_mask, connectivity=8
    )

    sources = []

    for i in range(1, num_labels):  # Skip background
        area = stats[i, cv2.CC_STAT_AREA]

        # Filter by size (light sources are usually small)
        if 10 < area < 10000:
            cx, cy = centroids[i]

            # Sample color at this location
            x = int(cx)
            y = int(cy)
            color = frame_rgb[y, x] if 0 <= y < frame_rgb.shape[0] and 0 <= x < frame_rgb.shape[1] else [1, 1, 1]

            # Estimate temperature from color
            rb_ratio = color[0] / max(color[2], 0.001)
            if rb_ratio > 1.2:
                temp = 3000
            elif rb_ratio > 1.0:
                temp = 4500
            else:
                temp = 6000

            sources.append({
                'position': (int(cx), int(cy)),
                'area': int(area),
                'color': tuple(float(c) for c in color),
                'estimated_temp': temp
            })

    return sources


def create_lighting_gradient_map(
    frame_rgb: np.ndarray,
    analysis: MixedLightingAnalysis
) -> np.ndarray:
    """
    Create a gradient map showing lighting temperature distribution.

    Useful for visualization and debugging.

    Args:
        frame_rgb: Input frame
        analysis: Mixed lighting analysis

    Returns:
        Gradient visualization (H, W, 3) showing temperature distribution
    """
    h, w = frame_rgb.shape[:2]

    # Create temperature map
    temp_map = np.zeros((h, w), dtype=np.float32)

    for zone in analysis.zones:
        x, y, zw, zh = zone.bbox
        temp_map[y:y + zh, x:x + zw] = zone.estimated_color_temp

    # Smooth the map
    temp_map = cv2.GaussianBlur(temp_map, (0, 0), 30)

    # Normalize to 0-1 (2000K to 10000K range)
    temp_normalized = (temp_map - 2000) / 8000
    temp_normalized = np.clip(temp_normalized, 0, 1)

    # Create color visualization (cool = blue, warm = orange)
    vis = np.zeros((h, w, 3), dtype=np.float32)

    # Blue channel (cool)
    vis[:, :, 2] = temp_normalized

    # Red channel (warm)
    vis[:, :, 0] = 1 - temp_normalized

    # Green (neutral middle)
    vis[:, :, 1] = 1 - np.abs(temp_normalized - 0.5) * 2

    return vis
