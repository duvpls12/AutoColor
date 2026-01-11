"""
Waveform Monitor Implementation

Standard broadcast waveform display showing luminance
distribution across horizontal position.
"""

import numpy as np
from typing import Tuple, Optional


def generate_waveform(
    frame_rgb: np.ndarray,
    output_width: int = 512,
    output_height: int = 256,
    color_mode: str = "luma"
) -> np.ndarray:
    """
    Generate waveform monitor visualization.

    Args:
        frame_rgb: Input frame as float32 0-1
        output_width: Width of waveform image
        output_height: Height of waveform image
        color_mode: "luma", "rgb", or "parade"

    Returns:
        Waveform visualization as uint8 RGB image
    """
    h, w, _ = frame_rgb.shape

    if color_mode == "luma":
        # Single luminance waveform
        luma = (
            0.2126 * frame_rgb[:, :, 0] +
            0.7152 * frame_rgb[:, :, 1] +
            0.0722 * frame_rgb[:, :, 2]
        )
        waveform = _generate_single_waveform(luma, output_width, output_height)

        # Green tint for luma
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        result[:, :, 1] = waveform

    elif color_mode == "rgb":
        # Overlaid RGB waveforms
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        result[:, :, 0] = _generate_single_waveform(
            frame_rgb[:, :, 0], output_width, output_height
        )
        result[:, :, 1] = _generate_single_waveform(
            frame_rgb[:, :, 1], output_width, output_height
        )
        result[:, :, 2] = _generate_single_waveform(
            frame_rgb[:, :, 2], output_width, output_height
        )

    elif color_mode == "parade":
        # Side-by-side RGB parade
        parade_width = output_width // 3
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)

        r_wf = _generate_single_waveform(
            frame_rgb[:, :, 0], parade_width, output_height
        )
        g_wf = _generate_single_waveform(
            frame_rgb[:, :, 1], parade_width, output_height
        )
        b_wf = _generate_single_waveform(
            frame_rgb[:, :, 2], parade_width, output_height
        )

        result[:, :parade_width, 0] = r_wf
        result[:, parade_width:parade_width * 2, 1] = g_wf
        result[:, parade_width * 2:parade_width * 3, 2] = b_wf

    else:
        raise ValueError(f"Unknown color_mode: {color_mode}")

    # Add graticule lines (10%, 50%, 90% IRE markers)
    result = _add_graticule(result)

    return result


def _generate_single_waveform(
    channel: np.ndarray,
    width: int,
    height: int
) -> np.ndarray:
    """Generate waveform for single channel."""
    h, w = channel.shape
    waveform = np.zeros((height, width), dtype=np.float32)

    # Sample columns
    x_indices = np.linspace(0, w - 1, width).astype(int)

    for out_x, in_x in enumerate(x_indices):
        column = channel[:, in_x]

        for val in column:
            # Map value (0-1) to y position (height-1 to 0)
            y = int((1 - np.clip(val, 0, 1)) * (height - 1))
            y = max(0, min(height - 1, y))
            waveform[y, out_x] += 1

    # Normalize and apply log scaling for visibility
    waveform = np.log1p(waveform * 10)
    max_val = waveform.max()
    if max_val > 0:
        waveform = waveform / max_val

    return (waveform * 255).astype(np.uint8)


def _add_graticule(waveform: np.ndarray) -> np.ndarray:
    """Add IRE level markers to waveform."""
    height = waveform.shape[0]

    # Draw horizontal lines at key IRE levels
    levels = [0.0, 0.1, 0.5, 0.9, 1.0]  # 0%, 10%, 50%, 90%, 100%
    gray_color = 40

    for level in levels:
        y = int((1 - level) * (height - 1))
        y = max(0, min(height - 1, y))
        waveform[y, :] = np.maximum(waveform[y, :], gray_color)

    return waveform


def generate_waveform_fast(
    frame_rgb: np.ndarray,
    output_width: int = 256,
    output_height: int = 128
) -> np.ndarray:
    """
    Fast waveform generation for real-time preview.

    Uses downsampling for speed.

    Args:
        frame_rgb: Input frame
        output_width: Output width
        output_height: Output height

    Returns:
        Luma waveform visualization
    """
    import cv2

    # Downsample input for speed
    h, w = frame_rgb.shape[:2]
    scale = min(256 / w, 256 / h)

    if scale < 1:
        new_w = int(w * scale)
        new_h = int(h * scale)
        frame_small = cv2.resize(frame_rgb, (new_w, new_h))
    else:
        frame_small = frame_rgb

    # Calculate luminance
    luma = (
        0.2126 * frame_small[:, :, 0] +
        0.7152 * frame_small[:, :, 1] +
        0.0722 * frame_small[:, :, 2]
    )

    return _generate_single_waveform(luma, output_width, output_height)


def analyze_waveform(frame_rgb: np.ndarray) -> dict:
    """
    Analyze frame using waveform data.

    Returns statistics useful for automatic correction.

    Args:
        frame_rgb: Input frame

    Returns:
        Dict with waveform analysis
    """
    luma = (
        0.2126 * frame_rgb[:, :, 0] +
        0.7152 * frame_rgb[:, :, 1] +
        0.0722 * frame_rgb[:, :, 2]
    )

    return {
        'min_ire': float(np.min(luma) * 100),
        'max_ire': float(np.max(luma) * 100),
        'avg_ire': float(np.mean(luma) * 100),
        'black_point': float(np.percentile(luma, 1) * 100),
        'white_point': float(np.percentile(luma, 99) * 100),
        'clipped_blacks_pct': float(np.sum(luma < 0.01) / luma.size * 100),
        'clipped_whites_pct': float(np.sum(luma > 0.99) / luma.size * 100),
    }
