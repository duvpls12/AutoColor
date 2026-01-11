"""
Window Detection for Real Estate Footage

Identifies blown-out window regions and applies localized correction
without affecting interior exposure.

Techniques:
1. Edge detection to find window frames
2. Luminance thresholding for overexposed regions
3. Connected component analysis
4. ML-based window segmentation (optional)
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import cv2


@dataclass
class WindowRegion:
    """Detected window region information."""
    mask: np.ndarray           # Binary mask of window area
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    center: Tuple[int, int]    # Center point
    area: int                  # Pixel area
    avg_luminance: float       # Average brightness of region
    is_clipped: bool           # True if highlights are blown
    confidence: float          # Detection confidence


def detect_windows(
    frame_rgb: np.ndarray,
    luminance_threshold: float = 0.92,
    min_area_pct: float = 0.5,
    max_area_pct: float = 40.0,
    aspect_ratio_range: Tuple[float, float] = (0.3, 3.0)
) -> List[WindowRegion]:
    """
    Detect window regions in frame.

    Algorithm:
    1. Convert to grayscale/luminance
    2. Threshold for very bright regions
    3. Apply morphological operations to clean up
    4. Find contours and filter by size
    5. Expand masks slightly to include window frames

    Args:
        frame_rgb: Input frame as float32 0-1
        luminance_threshold: Brightness threshold for detection
        min_area_pct: Minimum region size as % of frame
        max_area_pct: Maximum region size as % of frame
        aspect_ratio_range: Valid aspect ratio range for windows

    Returns:
        List of WindowRegion objects
    """
    # Calculate luminance
    luma = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    h, w = luma.shape
    total_pixels = h * w
    min_area = int(total_pixels * min_area_pct / 100)
    max_area = int(total_pixels * max_area_pct / 100)

    # Threshold bright regions
    bright_mask = (luma > luminance_threshold).astype(np.uint8)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)

    # Find contours
    contours, _ = cv2.findContours(
        bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    windows = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if min_area < area < max_area:
            x, y, cw, ch = cv2.boundingRect(contour)

            # Aspect ratio check - windows tend to be vertical or square
            aspect = ch / max(cw, 1)
            if not (aspect_ratio_range[0] < aspect < aspect_ratio_range[1]):
                continue

            # Create mask for this region
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, -1)

            # Calculate average luminance in region
            region_luma = luma[mask == 1]
            avg_luma = float(np.mean(region_luma)) if len(region_luma) > 0 else 0

            # Check if highlights are clipped (>10% at max)
            is_clipped = np.mean(region_luma >= 0.99) > 0.1

            # Calculate center
            M = cv2.moments(contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + cw // 2, y + ch // 2

            # Confidence based on how window-like the shape is
            # Windows typically have straight edges
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0

            confidence = solidity * 0.5
            if is_clipped:
                confidence += 0.3
            if 0.5 < aspect < 2.0:  # Typical window proportions
                confidence += 0.2

            windows.append(WindowRegion(
                mask=mask.astype(bool),
                bbox=(x, y, cw, ch),
                center=(cx, cy),
                area=int(area),
                avg_luminance=avg_luma,
                is_clipped=is_clipped,
                confidence=min(confidence, 1.0)
            ))

    return windows


def apply_window_correction(
    frame_linear: np.ndarray,
    windows: List[WindowRegion],
    target_brightness: float = 0.95,
    feather_pixels: int = 20,
    preserve_interior: bool = True
) -> np.ndarray:
    """
    Apply localized exposure reduction to window regions.

    Uses feathered mask for smooth transition between
    interior and exterior exposure.

    The "1.5 stop rule": exterior through windows should be
    ~1.5 stops brighter than interior, not blown out.

    Args:
        frame_linear: Linear RGB frame
        windows: List of detected windows
        target_brightness: Target max brightness for windows
        feather_pixels: Feather radius for mask
        preserve_interior: Protect interior from correction

    Returns:
        Corrected frame
    """
    result = frame_linear.copy()

    for window in windows:
        if not window.is_clipped:
            continue

        # Calculate required reduction
        reduction = target_brightness / max(window.avg_luminance, 0.01)
        reduction = np.clip(reduction, 0.3, 1.0)  # Don't over-darken

        # Create feathered mask
        mask_float = window.mask.astype(np.float32)
        if feather_pixels > 0:
            mask_float = cv2.GaussianBlur(
                mask_float, (0, 0), feather_pixels
            )

        # Apply reduction with feather
        mask_3ch = mask_float[:, :, np.newaxis]
        result = result * (1 - mask_3ch) + result * reduction * mask_3ch

    return np.clip(result, 0, 1).astype(np.float32)


def detect_window_frames(
    frame_rgb: np.ndarray,
    edge_threshold: float = 0.1
) -> np.ndarray:
    """
    Detect window frame edges to improve segmentation.

    Uses edge detection to find rectangular structures
    that likely represent window frames.

    Args:
        frame_rgb: Input frame
        edge_threshold: Edge detection threshold

    Returns:
        Binary mask of detected frame edges
    """
    # Convert to grayscale
    gray = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    # Convert to uint8 for Canny
    gray_uint8 = (np.clip(gray, 0, 1) * 255).astype(np.uint8)

    # Edge detection
    edges = cv2.Canny(gray_uint8, 50, 150)

    # Line detection
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100,
        minLineLength=50, maxLineGap=10
    )

    # Create mask of detected lines
    frame_mask = np.zeros_like(gray_uint8)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame_mask, (x1, y1), (x2, y2), 255, 2)

    return frame_mask


def calculate_window_pull(
    interior_exposure: float,
    window_exposure: float,
    target_difference_stops: float = 1.5
) -> float:
    """
    Calculate the window pull multiplier.

    Professional real estate standard: windows should be
    about 1.5 stops brighter than interior, not blown out.

    Args:
        interior_exposure: Current interior exposure (0-1)
        window_exposure: Current window exposure (0-1)
        target_difference_stops: Desired exposure difference

    Returns:
        Multiplier to apply to window regions
    """
    if interior_exposure <= 0 or window_exposure <= 0:
        return 1.0

    # Current difference in stops
    current_diff = np.log2(window_exposure / interior_exposure)

    # Target window exposure
    target_window = interior_exposure * (2 ** target_difference_stops)

    # Required multiplier
    multiplier = target_window / window_exposure

    return np.clip(multiplier, 0.2, 1.0)


def create_gradient_mask(
    shape: Tuple[int, int],
    center: Tuple[int, int],
    radius: int
) -> np.ndarray:
    """
    Create a radial gradient mask centered on a point.

    Useful for creating natural falloff around window regions.

    Args:
        shape: (height, width) of output mask
        center: (x, y) center point
        radius: Radius of gradient

    Returns:
        Gradient mask (0-1)
    """
    h, w = shape
    y, x = np.ogrid[:h, :w]

    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    mask = 1 - np.clip(dist / radius, 0, 1)

    return mask.astype(np.float32)
