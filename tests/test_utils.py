"""
Tests for Utils Module

Tests configuration, metadata, file management, and analytics.
"""

import pytest
from pathlib import Path
import json

from src.utils import (
    ProcessingConfig,
    ColorConfig,
    AppConfig,
    ConfigManager,
    get_config,
    VideoMetadata,
    format_duration,
    format_file_size,
    format_resolution,
    FileType,
    get_file_type,
    find_files,
    generate_output_path,
    ensure_unique_path,
    sanitize_filename,
    JobStatus,
    ProcessingMetrics,
    SessionStats,
    AnalyticsManager,
)


class TestConfig:
    """Tests for configuration management."""

    def test_processing_config_defaults(self):
        """Test processing config defaults."""
        config = ProcessingConfig()
        assert config.enable_gpu_acceleration is True
        assert config.max_concurrent_jobs == 4

    def test_color_config_defaults(self):
        """Test color config defaults."""
        config = ColorConfig()
        assert config.auto_detect_log is True
        assert config.lut_size == 33

    def test_app_config_to_dict(self):
        """Test app config serialization."""
        config = AppConfig()
        data = config.to_dict()
        assert "processing" in data
        assert "color" in data
        assert "ui" in data

    def test_app_config_from_dict(self):
        """Test app config deserialization."""
        data = {
            "processing": {"max_concurrent_jobs": 8},
            "color": {"lut_size": 65},
            "ui": {},
            "paths": {}
        }
        config = AppConfig.from_dict(data)
        assert config.processing.max_concurrent_jobs == 8
        assert config.color.lut_size == 65

    def test_config_manager(self, temp_dir):
        """Test config manager."""
        manager = ConfigManager(config_dir=temp_dir)
        assert manager is not None
        assert manager.config is not None

    def test_config_save_and_load(self, temp_dir):
        """Test saving and loading config."""
        manager = ConfigManager(config_dir=temp_dir)
        manager.config.processing.max_concurrent_jobs = 16
        manager.save()

        manager2 = ConfigManager(config_dir=temp_dir)
        assert manager2.config.processing.max_concurrent_jobs == 16


class TestMetadata:
    """Tests for metadata utilities."""

    def test_video_metadata_creation(self):
        """Test video metadata creation."""
        meta = VideoMetadata()
        assert meta.filename == ""
        assert meta.width == 0

    def test_format_duration(self):
        """Test duration formatting."""
        assert format_duration(65.5) == "01:05.500"
        assert format_duration(3661.0) == "01:01:01.000"

    def test_format_file_size(self):
        """Test file size formatting."""
        assert "KB" in format_file_size(1024)
        assert "MB" in format_file_size(1024 * 1024)
        assert "GB" in format_file_size(1024 * 1024 * 1024)

    def test_format_resolution(self):
        """Test resolution formatting."""
        assert "1080p" in format_resolution(1920, 1080)
        assert "4K" in format_resolution(3840, 2160)
        assert "1280x720" in format_resolution(1280, 720)


class TestFileManager:
    """Tests for file management."""

    def test_get_file_type_video(self):
        """Test video file type detection."""
        assert get_file_type(Path("test.mp4")) == FileType.VIDEO
        assert get_file_type(Path("test.mov")) == FileType.VIDEO
        assert get_file_type(Path("test.mxf")) == FileType.VIDEO

    def test_get_file_type_lut(self):
        """Test LUT file type detection."""
        assert get_file_type(Path("test.cube")) == FileType.LUT
        assert get_file_type(Path("test.3dl")) == FileType.LUT

    def test_get_file_type_timeline(self):
        """Test timeline file type detection."""
        assert get_file_type(Path("test.fcpxml")) == FileType.TIMELINE
        assert get_file_type(Path("test.edl")) == FileType.TIMELINE

    def test_generate_output_path(self, temp_dir):
        """Test output path generation."""
        input_path = temp_dir / "input" / "video.mp4"
        output_path = generate_output_path(
            input_path,
            output_dir=temp_dir / "output",
            suffix="_graded"
        )
        assert output_path.name == "video_graded.mp4"
        assert output_path.parent == temp_dir / "output"

    def test_ensure_unique_path(self, temp_dir):
        """Test unique path generation."""
        # Create a file
        test_file = temp_dir / "test.txt"
        test_file.write_text("test")

        unique = ensure_unique_path(test_file)
        assert unique != test_file
        assert "test_1" in unique.name

    def test_sanitize_filename(self):
        """Test filename sanitization."""
        assert sanitize_filename("normal.txt") == "normal.txt"
        assert sanitize_filename("file<>:name") == "file___name"
        assert sanitize_filename("  spaces  ") == "spaces"

    def test_find_files(self, temp_dir):
        """Test file finding."""
        # Create some test files
        (temp_dir / "video1.mp4").write_text("")
        (temp_dir / "video2.mp4").write_text("")
        (temp_dir / "doc.txt").write_text("")

        videos = find_files(temp_dir, file_type=FileType.VIDEO)
        assert len(videos) == 2


class TestAnalytics:
    """Tests for analytics."""

    def test_job_status_enum(self):
        """Test job status enum."""
        assert JobStatus.PENDING.value == "pending"
        assert JobStatus.COMPLETED.value == "completed"

    def test_processing_metrics(self):
        """Test processing metrics."""
        from datetime import datetime
        metrics = ProcessingMetrics(
            file_path="/path/to/file.mp4",
            start_time=datetime.now()
        )
        assert metrics.status == JobStatus.PENDING
        assert metrics.total_time == 0.0

    def test_processing_metrics_complete(self):
        """Test completing processing metrics."""
        from datetime import datetime
        metrics = ProcessingMetrics(
            file_path="/path/to/file.mp4",
            start_time=datetime.now()
        )
        metrics.frame_count = 100
        metrics.complete()

        assert metrics.status == JobStatus.COMPLETED
        assert metrics.end_time is not None
        assert metrics.total_time >= 0

    def test_session_stats(self):
        """Test session statistics."""
        from datetime import datetime
        session = SessionStats(
            session_id="test_session",
            start_time=datetime.now()
        )
        assert session.total_files == 0
        assert session.completed_files == 0

    def test_analytics_manager(self, temp_dir):
        """Test analytics manager."""
        manager = AnalyticsManager(data_dir=temp_dir)
        session = manager.start_session()

        assert session is not None
        assert manager.current_session is not None

        result = manager.end_session()
        assert result is not None
        assert manager.current_session is None
