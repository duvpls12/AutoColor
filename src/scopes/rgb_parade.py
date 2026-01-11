"""
RGB Parade Display

Shows separate waveforms for R, G, B channels side by side.
Useful for detecting color balance issues and channel clipping.
"""

import numpy as np
from typing import Tuple
import cv2


def generate_rgb_parade(
    frame_rgb: np.ndarray,
    output_width: int = 512,
    output_height: int = 256,
    show_overlap: bool = False
) -> np.ndarray:
    """
    Generate RGB parade waveform.

    Args:
        frame_rgb: Input frame as float32 0-1
        output_width: Total output width
        output_height: Output height
        show_overlap: If True, show channels overlapped

    Returns:
        RGB parade as uint8 RGB image
    """
    if show_overlap:
        return _generate_parade_overlapped(frame_rgb, output_width, output_height)
    else:
        return _generate_parade_separate(frame_rgb, output_width, output_height)


def _generate_parade_separate(
    frame_rgb: np.ndarray,
    output_width: int,
    output_height: int
) -> np.ndarray:
    """Generate side-by-side RGB parade."""
    parade_width = output_width // 3
    result = np.zeros((output_height, output_width, 3), dtype=np.uint8)

    # Generate each channel waveform
    r_wf = _generate_channel_waveform(
        frame_rgb[:, :, 0], parade_width, output_height
    )
    g_wf = _generate_channel_waveform(
        frame_rgb[:, :, 1], parade_width, output_height
    )
    b_wf = _generate_channel_waveform(
        frame_rgb[:, :, 2], parade_width, output_height
    )

    # Place in result (colored)
    result[:, :parade_width, 0] = r_wf
    result[:, parade_width:parade_width * 2, 1] = g_wf
    result[:, parade_width * 2:parade_width * 3, 2] = b_wf

    # Add graticule
    result = _add_parade_graticule(result, parade_width)

    return result


def _generate_parade_overlapped(
    frame_rgb: np.ndarray,
    output_width: int,
    output_height: int
) -> np.ndarray:
    """Generate overlapped RGB waveforms."""
    result = np.zeros((output_height, output_width, 3), dtype=np.uint8)

    # Generate each channel
    r_wf = _generate_channel_waveform(
        frame_rgb[:, :, 0], output_width, output_height
    )
    g_wf = _generate_channel_waveform(
        frame_rgb[:, :, 1], output_width, output_height
    )
    b_wf = _generate_channel_waveform(
        frame_rgb[:, :, 2], output_width, output_height
    )

    # Overlay with alpha blending
    result[:, :, 0] = r_wf
    result[:, :, 1] = g_wf
    result[:, :, 2] = b_wf

    return result


def _generate_channel_waveform(
    channel: np.ndarray,
    width: int,
    height: int
) -> np.ndarray:
    """Generate waveform for a single channel."""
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

    # Normalize and apply log scaling
    waveform = np.log1p(waveform * 10)
    max_val = waveform.max()
    if max_val > 0:
        waveform = waveform / max_val

    return (waveform * 255).astype(np.uint8)


def _add_parade_graticule(
    parade: np.ndarray,
    section_width: int
) -> np.ndarray:
    """Add graticule lines to parade display."""
    height = parade.shape[0]
    result = parade.copy()
    gray = 40

    # Horizontal lines at key levels
    levels = [0.0, 0.1, 0.5, 0.9, 1.0]
    for level in levels:
        y = int((1 - level) * (height - 1))
        y = max(0, min(height - 1, y))
        result[y, :, :] = np.maximum(result[y, :, :], gray)

    # Vertical separators
    for i in range(1, 3):
        x = i * section_width
        result[:, x, :] = np.maximum(result[:, x, :], gray)

    return result


def analyze_rgb_parade(frame_rgb: np.ndarray) -> dict:
    """
    Analyze RGB channel balance from parade data.

    Args:
        frame_rgb: Input frame

    Returns:
        Dict with channel analysis
    """
    r = frame_rgb[:, :, 0]
    g = frame_rgb[:, :, 1]
    b = frame_rgb[:, :, 2]

    return {
        'r_mean': float(np.mean(r)),
        'g_mean': float(np.mean(g)),
        'b_mean': float(np.mean(b)),
        'r_black': float(np.percentile(r, 1)),
        'g_black': float(np.percentile(g, 1)),
        'b_black': float(np.percentile(b, 1)),
        'r_white': float(np.percentile(r, 99)),
        'g_white': float(np.percentile(g, 99)),
        'b_white': float(np.percentile(b, 99)),
        'r_clipped': float(np.sum(r > 0.99) / r.size * 100),
        'g_clipped': float(np.sum(g > 0.99) / g.size * 100),
        'b_clipped': float(np.sum(b > 0.99) / b.size * 100),
        'r_crushed': float(np.sum(r < 0.01) / r.size * 100),
        'g_crushed': float(np.sum(g < 0.01) / g.size * 100),
        'b_crushed': float(np.sum(b < 0.01) / b.size * 100),
        # Channel balance
        'rg_balance': float(np.mean(r) / max(np.mean(g), 0.001)),
        'bg_balance': float(np.mean(b) / max(np.mean(g), 0.001)),
    }


def detect_channel_clipping(frame_rgb: np.ndarray) -> dict:
    """
    Detect which channels have clipping issues.

    Args:
        frame_rgb: Input frame

    Returns:
        Dict with clipping detection for each channel
    """
    threshold_clip = 0.01  # 1% of pixels clipped

    r = frame_rgb[:, :, 0]
    g = frame_rgb[:, :, 1]
    b = frame_rgb[:, :, 2]

    r_clip_high = np.sum(r > 0.99) / r.size
    g_clip_high = np.sum(g > 0.99) / g.size
    b_clip_high = np.sum(b > 0.99) / b.size

    r_clip_low = np.sum(r < 0.01) / r.size
    g_clip_low = np.sum(g < 0.01) / g.size
    b_clip_low = np.sum(b < 0.01) / b.size

    return {
        'r_highlight_clipped': r_clip_high > threshold_clip,
        'g_highlight_clipped': g_clip_high > threshold_clip,
        'b_highlight_clipped': b_clip_high > threshold_clip,
        'r_shadow_crushed': r_clip_low > threshold_clip,
        'g_shadow_crushed': g_clip_low > threshold_clip,
        'b_shadow_crushed': b_clip_low > threshold_clip,
        'any_highlight_clipped': max(r_clip_high, g_clip_high, b_clip_high) > threshold_clip,
        'any_shadow_crushed': max(r_clip_low, g_clip_low, b_clip_low) > threshold_clip,
    }
