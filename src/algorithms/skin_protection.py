"""
Skin Tone Detection and Protection

Detects skin tones in footage and protects them from aggressive
color corrections. All human skin falls along the "I-line" on
vectorscope at approximately 123°, varying only in saturation
and luminance.

Features:
- YCbCr-based skin detection
- HSV-based skin detection
- Skin region expansion and feathering
- Original skin tone preservation
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import cv2


@dataclass
class SkinDetectionResult:
    """Results from skin tone detection."""
    mask: np.ndarray           # Binary mask of skin pixels
    feathered_mask: np.ndarray # Feathered version for blending
    pixel_count: int           # Number of skin pixels
    coverage_percent: float    # Percentage of frame
    avg_color: Tuple[float, float, float]  # Average skin color (RGB)
    confidence: float          # Detection confidence


# Skin tone detection thresholds (YCbCr space)
# Based on "Detecting Skin in Images" - Kakumanu et al.
SKIN_YCBCR_MIN = (80, 133, 77)   # Min (Y, Cr, Cb)
SKIN_YCBCR_MAX = (255, 173, 127)  # Max (Y, Cr, Cb)

# HSV-based skin detection
# More permissive but can catch non-skin
SKIN_HSV_MIN = (0, 20, 70)     # Min (H, S, V)
SKIN_HSV_MAX = (20, 150, 255)  # Max (H, S, V)


def detect_skin_pixels(
    frame_rgb: np.ndarray,
    method: str = "ycbcr"
) -> np.ndarray:
    """
    Detect skin tone pixels in frame.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        method: Detection method ("ycbcr" or "hsv")

    Returns:
        Binary mask of skin pixels
    """
    # Convert to uint8 for OpenCV
    frame_uint8 = (np.clip(frame_rgb, 0, 1) * 255).astype(np.uint8)

    if method == "ycbcr":
        return _detect_skin_ycbcr(frame_uint8)
    elif method == "hsv":
        return _detect_skin_hsv(frame_uint8)
    else:
        # Combine both methods
        ycbcr_mask = _detect_skin_ycbcr(frame_uint8)
        hsv_mask = _detect_skin_hsv(frame_uint8)
        return ycbcr_mask & hsv_mask


def _detect_skin_ycbcr(frame_uint8: np.ndarray) -> np.ndarray:
    """Detect skin using YCbCr color space."""
    # Convert RGB to YCrCb (OpenCV uses YCrCb, not YCbCr)
    ycrcb = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2YCrCb)

    # Create mask based on thresholds
    # Note: OpenCV YCrCb order is Y, Cr, Cb
    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]

    mask = (
        (y >= SKIN_YCBCR_MIN[0]) &
        (cr >= SKIN_YCBCR_MIN[1]) & (cr <= SKIN_YCBCR_MAX[1]) &
        (cb >= SKIN_YCBCR_MIN[2]) & (cb <= SKIN_YCBCR_MAX[2])
    )

    return mask


def _detect_skin_hsv(frame_uint8: np.ndarray) -> np.ndarray:
    """Detect skin using HSV color space."""
    hsv = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2HSV)

    # Create mask
    lower = np.array(SKIN_HSV_MIN, dtype=np.uint8)
    upper = np.array(SKIN_HSV_MAX, dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    # Also check for skin tones wrapping around hue = 0
    # (red/orange can be at H=0 or H=180)
    lower2 = np.array([170, 20, 70], dtype=np.uint8)
    upper2 = np.array([180, 150, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower2, upper2)

    return (mask | mask2) > 0


def detect_skin_regions(
    frame_rgb: np.ndarray,
    min_region_size: int = 1000,
    expansion_pixels: int = 5,
    feather_pixels: int = 10
) -> SkinDetectionResult:
    """
    Detect and analyze skin regions in frame.

    Args:
        frame_rgb: Input frame as float32 0-1 RGB
        min_region_size: Minimum pixel count for valid skin region
        expansion_pixels: Pixels to expand detected regions
        feather_pixels: Pixels of feathering at edges

    Returns:
        SkinDetectionResult with masks and analysis
    """
    # Detect skin pixels
    raw_mask = detect_skin_pixels(frame_rgb)

    # Remove small noise regions
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_cleaned = cv2.morphologyEx(
        raw_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel
    )

    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_cleaned, connectivity=8
    )

    # Filter small regions
    final_mask = np.zeros_like(mask_cleaned, dtype=np.uint8)
    for i in range(1, num_labels):  # Skip background (label 0)
        if stats[i, cv2.CC_STAT_AREA] >= min_region_size:
            final_mask[labels == i] = 1

    # Expand mask to include edges of skin
    if expansion_pixels > 0:
        expand_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (expansion_pixels * 2 + 1, expansion_pixels * 2 + 1)
        )
        final_mask = cv2.dilate(final_mask, expand_kernel)

    # Create feathered mask
    feathered = final_mask.astype(np.float32)
    if feather_pixels > 0:
        feathered = cv2.GaussianBlur(feathered, (0, 0), feather_pixels)

    # Calculate statistics
    pixel_count = int(np.sum(final_mask))
    total_pixels = frame_rgb.shape[0] * frame_rgb.shape[1]
    coverage = pixel_count / total_pixels * 100

    # Average color of skin regions
    if pixel_count > 0:
        skin_pixels = frame_rgb[final_mask > 0]
        avg_color = (
            float(np.mean(skin_pixels[:, 0])),
            float(np.mean(skin_pixels[:, 1])),
            float(np.mean(skin_pixels[:, 2]))
        )
    else:
        avg_color = (0.0, 0.0, 0.0)

    # Confidence based on coverage and color consistency
    confidence = min(coverage / 10, 1.0)  # Up to 10% coverage = full confidence

    return SkinDetectionResult(
        mask=final_mask.astype(bool),
        feathered_mask=feathered,
        pixel_count=pixel_count,
        coverage_percent=coverage,
        avg_color=avg_color,
        confidence=confidence
    )


def protect_skin_tones(
    original: np.ndarray,
    processed: np.ndarray,
    mask: np.ndarray,
    protection_strength: float = 0.7
) -> np.ndarray:
    """
    Blend original skin tones back into processed image.

    Preserves natural skin appearance while allowing global
    corrections to affect the rest of the image.

    Args:
        original: Original frame before corrections
        processed: Frame after color corrections
        mask: Skin mask (can be feathered)
        protection_strength: How much to preserve original (0-1)

    Returns:
        Frame with protected skin tones
    """
    # Ensure mask is float for blending
    if mask.dtype == bool:
        mask_float = mask.astype(np.float32)
    else:
        mask_float = mask.astype(np.float32)

    # Expand to 3 channels
    mask_3ch = mask_float[:, :, np.newaxis]

    # Blend: more original in skin areas, more processed elsewhere
    blend_amount = mask_3ch * protection_strength
    result = processed * (1 - blend_amount) + original * blend_amount

    return np.clip(result, 0, 1).astype(np.float32)


def adjust_skin_exposure(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    target_luminance: float = 0.5
) -> np.ndarray:
    """
    Adjust exposure specifically in skin regions.

    Useful when faces are too dark or too bright relative
    to the rest of the image.

    Args:
        frame_rgb: Input frame
        mask: Skin mask
        target_luminance: Target skin brightness (0-1)

    Returns:
        Frame with adjusted skin exposure
    """
    # Current skin luminance
    luma = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    skin_luma = luma[mask > 0]
    if len(skin_luma) == 0:
        return frame_rgb

    current_skin_luma = np.mean(skin_luma)

    # Calculate correction
    if current_skin_luma > 0:
        correction = target_luminance / current_skin_luma
    else:
        correction = 1.0

    # Limit correction range
    correction = np.clip(correction, 0.7, 1.5)

    # Apply correction only to skin regions
    mask_3ch = mask.astype(np.float32)[:, :, np.newaxis]
    result = frame_rgb * (1 + (correction - 1) * mask_3ch)

    return np.clip(result, 0, 1).astype(np.float32)


def vectorscope_skin_line_distance(
    frame_rgb: np.ndarray,
    mask: np.ndarray
) -> float:
    """
    Calculate how far skin colors are from the ideal "I-line".

    The I-line on a vectorscope represents ideal skin tones at
    approximately 123° hue. Skin should fall along this line
    regardless of ethnicity (varies in saturation, not hue).

    Args:
        frame_rgb: Input frame
        mask: Skin mask

    Returns:
        Average distance from I-line (lower is better)
    """
    # Extract skin pixels
    skin_pixels = frame_rgb[mask > 0]
    if len(skin_pixels) == 0:
        return 0.0

    # Convert to Cb/Cr (normalized to -0.5 to 0.5)
    r = skin_pixels[:, 0]
    g = skin_pixels[:, 1]
    b = skin_pixels[:, 2]

    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    # I-line is at approximately 123° in Cb/Cr space
    # This corresponds to a specific Cb/Cr ratio
    i_line_angle = np.radians(123)
    i_line_direction = np.array([np.cos(i_line_angle), np.sin(i_line_angle)])

    # Calculate perpendicular distance to I-line
    points = np.column_stack([cb, cr])
    distances = np.abs(np.cross(i_line_direction, points))

    return float(np.mean(distances))
