"""
Vectorscope Display

Shows color distribution in a circular display representing
hue (angle) and saturation (radius).
"""

import numpy as np
from typing import Tuple
import cv2


def generate_vectorscope(
    frame_rgb: np.ndarray,
    output_size: int = 256,
    show_skin_line: bool = True,
    show_targets: bool = True
) -> np.ndarray:
    """
    Generate vectorscope visualization.

    Args:
        frame_rgb: Input frame as float32 0-1
        output_size: Size of square output
        show_skin_line: Show skin tone reference line
        show_targets: Show color target boxes

    Returns:
        Vectorscope as uint8 RGB image
    """
    # Create output image
    vectorscope = np.zeros((output_size, output_size, 3), dtype=np.float32)

    # Convert to YCbCr
    # Using standard coefficients
    y = 0.299 * frame_rgb[:, :, 0] + 0.587 * frame_rgb[:, :, 1] + 0.114 * frame_rgb[:, :, 2]
    cb = -0.168736 * frame_rgb[:, :, 0] - 0.331264 * frame_rgb[:, :, 1] + 0.5 * frame_rgb[:, :, 2]
    cr = 0.5 * frame_rgb[:, :, 0] - 0.418688 * frame_rgb[:, :, 1] - 0.081312 * frame_rgb[:, :, 2]

    # Cb and Cr range is -0.5 to 0.5
    # Map to vectorscope coordinates
    center = output_size // 2
    scale = output_size * 0.8  # Leave margin

    # Flatten and sample for speed
    cb_flat = cb.flatten()
    cr_flat = cr.flatten()

    # Subsample if too many pixels
    max_samples = 100000
    if len(cb_flat) > max_samples:
        indices = np.random.choice(len(cb_flat), max_samples, replace=False)
        cb_flat = cb_flat[indices]
        cr_flat = cr_flat[indices]

    # Convert to pixel coordinates
    x_coords = (cb_flat * scale + center).astype(int)
    y_coords = (center - cr_flat * scale).astype(int)  # Flip Y

    # Clip to valid range
    x_coords = np.clip(x_coords, 0, output_size - 1)
    y_coords = np.clip(y_coords, 0, output_size - 1)

    # Accumulate points
    for x, y in zip(x_coords, y_coords):
        vectorscope[y, x, :] += 1

    # Normalize and apply log scaling
    vectorscope = np.log1p(vectorscope * 10)
    max_val = vectorscope.max()
    if max_val > 0:
        vectorscope = vectorscope / max_val

    # Convert to RGB visualization
    result = (vectorscope * 255).astype(np.uint8)

    # Add graticule
    result = _add_vectorscope_graticule(
        result, output_size, show_skin_line, show_targets
    )

    return result


def _add_vectorscope_graticule(
    vectorscope: np.ndarray,
    size: int,
    show_skin_line: bool,
    show_targets: bool
) -> np.ndarray:
    """Add graticule overlay to vectorscope."""
    center = size // 2
    result = vectorscope.copy()

    # Draw circles at 25%, 50%, 75%, 100% saturation
    gray = (40, 40, 40)
    for radius_pct in [0.25, 0.5, 0.75, 1.0]:
        radius = int(center * radius_pct * 0.8)
        cv2.circle(result, (center, center), radius, gray, 1)

    # Draw crosshairs
    cv2.line(result, (center, 0), (center, size - 1), gray, 1)
    cv2.line(result, (0, center), (size - 1, center), gray, 1)

    # Skin tone line (I-line at ~123°)
    if show_skin_line:
        angle = np.radians(123)
        skin_color = (80, 80, 0)  # Yellow-ish
        x_end = int(center + np.cos(angle) * center * 0.9)
        y_end = int(center - np.sin(angle) * center * 0.9)
        cv2.line(result, (center, center), (x_end, y_end), skin_color, 1)

    # Color targets (R, Y, G, C, B, M)
    if show_targets:
        targets = [
            (0, 'R', (255, 0, 0)),      # Red
            (60, 'Y', (255, 255, 0)),   # Yellow
            (120, 'G', (0, 255, 0)),    # Green
            (180, 'C', (0, 255, 255)),  # Cyan
            (240, 'B', (0, 0, 255)),    # Blue
            (300, 'M', (255, 0, 255)),  # Magenta
        ]

        for angle_deg, label, color in targets:
            angle = np.radians(angle_deg - 90)  # Offset to match vectorscope
            radius = int(center * 0.75)
            x = int(center + np.cos(angle) * radius)
            y = int(center - np.sin(angle) * radius)

            # Draw small target box
            box_size = 8
            cv2.rectangle(
                result,
                (x - box_size, y - box_size),
                (x + box_size, y + box_size),
                (60, 60, 60), 1
            )

    return result


def generate_vectorscope_fast(
    frame_rgb: np.ndarray,
    output_size: int = 128
) -> np.ndarray:
    """
    Fast vectorscope for real-time preview.

    Args:
        frame_rgb: Input frame
        output_size: Output size

    Returns:
        Vectorscope visualization
    """
    # Downsample input
    h, w = frame_rgb.shape[:2]
    scale = min(128 / w, 128 / h)

    if scale < 1:
        new_w = int(w * scale)
        new_h = int(h * scale)
        frame_small = cv2.resize(frame_rgb, (new_w, new_h))
    else:
        frame_small = frame_rgb

    return generate_vectorscope(
        frame_small, output_size,
        show_skin_line=False, show_targets=False
    )


def analyze_vectorscope(frame_rgb: np.ndarray) -> dict:
    """
    Analyze color distribution from vectorscope perspective.

    Args:
        frame_rgb: Input frame

    Returns:
        Dict with vectorscope analysis
    """
    # Calculate Cb/Cr
    cb = -0.168736 * frame_rgb[:, :, 0] - 0.331264 * frame_rgb[:, :, 1] + 0.5 * frame_rgb[:, :, 2]
    cr = 0.5 * frame_rgb[:, :, 0] - 0.418688 * frame_rgb[:, :, 1] - 0.081312 * frame_rgb[:, :, 2]

    # Calculate saturation (radius from center)
    saturation = np.sqrt(cb ** 2 + cr ** 2)

    # Calculate hue (angle)
    hue = np.degrees(np.arctan2(cr, cb))
    hue[hue < 0] += 360

    # Find dominant hue
    hist, bins = np.histogram(hue.flatten(), bins=36, range=(0, 360))
    dominant_hue = bins[np.argmax(hist)]

    return {
        'avg_saturation': float(np.mean(saturation)),
        'max_saturation': float(np.max(saturation)),
        'dominant_hue': float(dominant_hue),
        'hue_spread': float(np.std(hue)),
        'color_cast_angle': float(np.mean(hue)),
    }


def check_skin_on_line(frame_rgb: np.ndarray, skin_mask: np.ndarray) -> dict:
    """
    Check if detected skin tones fall on the I-line.

    All human skin, regardless of ethnicity, should fall
    along the I-line at approximately 123° on a vectorscope.

    Args:
        frame_rgb: Input frame
        skin_mask: Boolean mask of skin pixels

    Returns:
        Dict with skin line analysis
    """
    if np.sum(skin_mask) == 0:
        return {
            'has_skin': False,
            'on_line': False,
            'deviation': 0.0
        }

    # Extract skin pixels
    skin_pixels = frame_rgb[skin_mask]

    # Calculate Cb/Cr for skin
    cb = -0.168736 * skin_pixels[:, 0] - 0.331264 * skin_pixels[:, 1] + 0.5 * skin_pixels[:, 2]
    cr = 0.5 * skin_pixels[:, 0] - 0.418688 * skin_pixels[:, 1] - 0.081312 * skin_pixels[:, 2]

    # I-line is at 123°
    i_line_angle = np.radians(123)
    i_line_direction = np.array([np.cos(i_line_angle), np.sin(i_line_angle)])

    # Calculate perpendicular distance to I-line
    points = np.column_stack([cb, cr])
    distances = np.abs(np.cross(i_line_direction, points))
    avg_distance = float(np.mean(distances))

    return {
        'has_skin': True,
        'on_line': avg_distance < 0.05,
        'deviation': avg_distance,
        'avg_cb': float(np.mean(cb)),
        'avg_cr': float(np.mean(cr)),
    }
