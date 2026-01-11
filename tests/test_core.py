"""
Tests for Core Module

Tests LOG detection, transforms, LUT engine, and color pipeline.
"""

import pytest
import numpy as np
from pathlib import Path

from src.core import (
    LogFormat,
    ColorGamut,
    detect_log_format,
    slog3_to_linear,
    linear_to_slog3,
    vlog_to_linear,
    linear_to_vlog,
    apply_gamut_conversion,
    LUT3D,
    generate_lut,
    apply_lut,
    ColorPipeline,
)


class TestLogDetection:
    """Tests for LOG format detection."""

    def test_detect_log_format_returns_enum(self, sample_frame):
        """Test that detect_log_format returns a LogFormat enum."""
        log_format, confidence = detect_log_format(sample_frame)
        assert isinstance(log_format, LogFormat)
        assert isinstance(confidence, float)
        assert 0 <= confidence <= 1

    def test_detect_log_format_with_filename_hint(self, sample_frame):
        """Test detection with filename hints."""
        # Sony naming convention
        log_format, _ = detect_log_format(
            sample_frame,
            filename="C0001_SLog3.mp4"
        )
        assert log_format in [LogFormat.SLOG3, LogFormat.UNKNOWN]

    def test_detect_log_format_with_metadata(self, sample_log_frame):
        """Test detection with metadata."""
        log_format, confidence = detect_log_format(
            sample_log_frame,
            metadata={"codec": "XAVC"}
        )
        assert isinstance(log_format, LogFormat)


class TestLogTransforms:
    """Tests for LOG transform functions."""

    def test_slog3_roundtrip(self):
        """Test S-Log3 encode/decode roundtrip."""
        linear_values = np.array([0.0, 0.18, 0.5, 1.0])
        encoded = linear_to_slog3(linear_values)
        decoded = slog3_to_linear(encoded)
        np.testing.assert_allclose(linear_values, decoded, rtol=1e-5)

    def test_vlog_roundtrip(self):
        """Test V-Log encode/decode roundtrip."""
        linear_values = np.array([0.01, 0.18, 0.5, 1.0])
        encoded = linear_to_vlog(linear_values)
        decoded = vlog_to_linear(encoded)
        np.testing.assert_allclose(linear_values, decoded, rtol=1e-5)

    def test_slog3_range(self):
        """Test S-Log3 output range."""
        linear = np.linspace(0, 1, 100)
        encoded = linear_to_slog3(linear)
        assert np.all(encoded >= 0)
        assert np.all(encoded <= 1)

    def test_gamut_conversion_identity(self, sample_frame):
        """Test identity gamut conversion."""
        result = apply_gamut_conversion(
            sample_frame,
            ColorGamut.SGAMUT3,
            ColorGamut.SGAMUT3
        )
        np.testing.assert_allclose(sample_frame, result, rtol=1e-5)


class TestLUTEngine:
    """Tests for LUT generation and application."""

    def test_lut3d_creation(self):
        """Test LUT3D creation."""
        lut = LUT3D(size=17)
        assert lut.size == 17
        assert lut.data.shape == (17, 17, 17, 3)

    def test_lut3d_identity(self):
        """Test identity LUT values."""
        lut = LUT3D(size=17)
        lut.initialize_identity()

        # Check corner values
        assert np.allclose(lut.data[0, 0, 0], [0, 0, 0])
        assert np.allclose(lut.data[-1, -1, -1], [1, 1, 1])

    def test_generate_lut(self):
        """Test LUT generation from function."""
        def gamma_correction(rgb):
            return np.power(rgb, 1/2.2)

        lut = generate_lut(gamma_correction, size=17)
        assert isinstance(lut, LUT3D)
        assert lut.size == 17

    def test_apply_lut(self, sample_frame):
        """Test LUT application."""
        lut = LUT3D(size=17)
        lut.initialize_identity()

        result = apply_lut(sample_frame, lut)
        assert result.shape == sample_frame.shape
        np.testing.assert_allclose(result, sample_frame, rtol=1e-4)


class TestColorPipeline:
    """Tests for color pipeline."""

    def test_pipeline_creation(self):
        """Test pipeline creation."""
        pipeline = ColorPipeline()
        assert pipeline is not None

    def test_pipeline_process_frame(self, sample_frame):
        """Test processing a frame through the pipeline."""
        pipeline = ColorPipeline()
        result = pipeline.process_frame(sample_frame)

        assert result.shape == sample_frame.shape
        assert result.dtype == sample_frame.dtype
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    def test_pipeline_with_settings(self, sample_frame):
        """Test pipeline with custom settings."""
        pipeline = ColorPipeline()
        pipeline.contrast = 1.1
        pipeline.saturation = 0.9

        result = pipeline.process_frame(sample_frame)
        assert result.shape == sample_frame.shape

    def test_pipeline_bypass(self, sample_frame):
        """Test pipeline bypass mode."""
        pipeline = ColorPipeline()
        pipeline.bypass = True

        result = pipeline.process_frame(sample_frame)
        np.testing.assert_array_equal(result, sample_frame)
