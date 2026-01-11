"""
Tests for Scopes Module

Tests waveform, vectorscope, RGB parade, and histogram.
"""

import pytest
import numpy as np

from src.scopes import (
    generate_waveform,
    generate_waveform_fast,
    analyze_waveform,
    generate_vectorscope,
    generate_vectorscope_fast,
    analyze_vectorscope,
    check_skin_on_line,
    generate_rgb_parade,
    analyze_rgb_parade,
    detect_channel_clipping,
    generate_histogram,
    analyze_histogram,
    detect_exposure_issues,
)


class TestWaveform:
    """Tests for waveform scope."""

    def test_generate_waveform(self, sample_frame):
        """Test waveform generation."""
        waveform = generate_waveform(sample_frame)
        assert waveform is not None
        assert isinstance(waveform, np.ndarray)
        assert len(waveform.shape) >= 2

    def test_generate_waveform_fast(self, sample_frame):
        """Test fast waveform generation."""
        waveform = generate_waveform_fast(sample_frame)
        assert waveform is not None

    def test_analyze_waveform(self, sample_frame):
        """Test waveform analysis."""
        waveform = generate_waveform(sample_frame)
        analysis = analyze_waveform(waveform)
        assert isinstance(analysis, dict)

    def test_waveform_shape(self, sample_frame):
        """Test waveform dimensions."""
        waveform = generate_waveform(sample_frame, height=256)
        assert waveform.shape[0] == 256


class TestVectorscope:
    """Tests for vectorscope."""

    def test_generate_vectorscope(self, sample_frame):
        """Test vectorscope generation."""
        vectorscope = generate_vectorscope(sample_frame)
        assert vectorscope is not None
        assert isinstance(vectorscope, np.ndarray)

    def test_generate_vectorscope_fast(self, sample_frame):
        """Test fast vectorscope generation."""
        vectorscope = generate_vectorscope_fast(sample_frame)
        assert vectorscope is not None

    def test_analyze_vectorscope(self, sample_frame):
        """Test vectorscope analysis."""
        vectorscope = generate_vectorscope(sample_frame)
        analysis = analyze_vectorscope(vectorscope)
        assert isinstance(analysis, dict)

    def test_check_skin_on_line(self, sample_skin_frame):
        """Test skin tone line check."""
        vectorscope = generate_vectorscope(sample_skin_frame)
        result = check_skin_on_line(vectorscope)
        assert isinstance(result, dict)
        assert "on_skin_line" in result

    def test_vectorscope_circular(self, sample_frame):
        """Test vectorscope is roughly circular."""
        vectorscope = generate_vectorscope(sample_frame, size=256)
        assert vectorscope.shape[0] == vectorscope.shape[1] == 256


class TestRGBParade:
    """Tests for RGB parade scope."""

    def test_generate_rgb_parade(self, sample_frame):
        """Test RGB parade generation."""
        parade = generate_rgb_parade(sample_frame)
        assert parade is not None
        assert isinstance(parade, np.ndarray)

    def test_analyze_rgb_parade(self, sample_frame):
        """Test RGB parade analysis."""
        parade = generate_rgb_parade(sample_frame)
        analysis = analyze_rgb_parade(parade)
        assert isinstance(analysis, dict)

    def test_detect_channel_clipping(self, color_bars_frame):
        """Test channel clipping detection."""
        clipping = detect_channel_clipping(color_bars_frame)
        assert isinstance(clipping, dict)
        assert "red_clipping" in clipping
        assert "green_clipping" in clipping
        assert "blue_clipping" in clipping


class TestHistogram:
    """Tests for histogram scope."""

    def test_generate_histogram(self, sample_frame):
        """Test histogram generation."""
        histogram = generate_histogram(sample_frame)
        assert histogram is not None
        assert isinstance(histogram, np.ndarray)

    def test_analyze_histogram(self, sample_frame):
        """Test histogram analysis."""
        histogram = generate_histogram(sample_frame)
        analysis = analyze_histogram(histogram)
        assert isinstance(analysis, dict)

    def test_detect_exposure_issues(self, sample_frame):
        """Test exposure issue detection."""
        histogram = generate_histogram(sample_frame)
        issues = detect_exposure_issues(histogram)
        assert isinstance(issues, dict)
        assert "underexposed" in issues
        assert "overexposed" in issues

    def test_histogram_bins(self, sample_frame):
        """Test histogram bin count."""
        histogram = generate_histogram(sample_frame, bins=256)
        # Should have bins for each channel
        assert histogram.shape[-1] == 256 or len(histogram) == 256
