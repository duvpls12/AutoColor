"""
Pytest Configuration and Fixtures

Provides common fixtures for RealGrade Pro tests.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import shutil


@pytest.fixture
def test_data_dir():
    """Get the test data directory."""
    return Path(__file__).parent / "test_data"


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    temp_path = Path(tempfile.mkdtemp(prefix="realgrade_test_"))
    yield temp_path
    # Cleanup
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_frame():
    """Create a sample 1920x1080 RGB frame."""
    # Create a gradient test pattern
    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), dtype=np.float32)

    # Horizontal gradient (red)
    frame[:, :, 0] = np.linspace(0, 1, w)
    # Vertical gradient (green)
    frame[:, :, 1] = np.linspace(0, 1, h)[:, np.newaxis]
    # Diagonal gradient (blue)
    frame[:, :, 2] = (frame[:, :, 0] + frame[:, :, 1]) / 2

    return frame


@pytest.fixture
def sample_frame_8bit():
    """Create a sample 1920x1080 8-bit RGB frame."""
    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    frame[:, :, 0] = np.linspace(0, 255, w).astype(np.uint8)
    frame[:, :, 1] = np.linspace(0, 255, h)[:, np.newaxis].astype(np.uint8)
    frame[:, :, 2] = ((frame[:, :, 0].astype(int) + frame[:, :, 1].astype(int)) // 2).astype(np.uint8)

    return frame


@pytest.fixture
def sample_log_frame():
    """Create a sample frame simulating LOG footage."""
    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), dtype=np.float32)

    # Simulate LOG characteristics (compressed dynamic range)
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)

    # S-Log3 style compression
    for c in range(3):
        linear = np.outer(y, x)
        # Simulate LOG encoding
        log_val = 0.2 + 0.6 * np.power(linear, 0.5)
        frame[:, :, c] = log_val

    return frame


@pytest.fixture
def sample_window_frame():
    """Create a frame with a simulated bright window."""
    h, w = 1080, 1920
    frame = np.ones((h, w, 3), dtype=np.float32) * 0.4

    # Add a bright window region
    window_y, window_x = h // 3, w // 3
    window_h, window_w = h // 3, w // 4

    frame[window_y:window_y + window_h, window_x:window_x + window_w, :] = 0.95

    return frame


@pytest.fixture
def sample_skin_frame():
    """Create a frame with simulated skin tones."""
    h, w = 540, 960
    frame = np.ones((h, w, 3), dtype=np.float32) * 0.5

    # Add skin-tone colored region (approximate RGB values)
    skin_y, skin_x = h // 4, w // 4
    skin_h, skin_w = h // 2, w // 2

    # Typical skin tone RGB values (normalized)
    frame[skin_y:skin_y + skin_h, skin_x:skin_x + skin_w, 0] = 0.78  # R
    frame[skin_y:skin_y + skin_h, skin_x:skin_x + skin_w, 1] = 0.57  # G
    frame[skin_y:skin_y + skin_h, skin_x:skin_x + skin_w, 2] = 0.45  # B

    return frame


@pytest.fixture
def neutral_gray_frame():
    """Create a neutral gray test frame."""
    h, w = 540, 960
    frame = np.ones((h, w, 3), dtype=np.float32) * 0.5
    return frame


@pytest.fixture
def color_bars_frame():
    """Create a standard color bars test pattern."""
    h, w = 1080, 1920

    # 8 color bars
    colors = [
        [1.0, 1.0, 1.0],  # White
        [1.0, 1.0, 0.0],  # Yellow
        [0.0, 1.0, 1.0],  # Cyan
        [0.0, 1.0, 0.0],  # Green
        [1.0, 0.0, 1.0],  # Magenta
        [1.0, 0.0, 0.0],  # Red
        [0.0, 0.0, 1.0],  # Blue
        [0.0, 0.0, 0.0],  # Black
    ]

    frame = np.zeros((h, w, 3), dtype=np.float32)
    bar_width = w // len(colors)

    for i, color in enumerate(colors):
        x_start = i * bar_width
        x_end = (i + 1) * bar_width if i < len(colors) - 1 else w
        frame[:, x_start:x_end, :] = color

    return frame
