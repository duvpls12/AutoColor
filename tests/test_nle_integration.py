"""
Tests for NLE Integration Module

Tests timeline parsing, EDL handling, and export functionality.
"""

import pytest
from pathlib import Path
import tempfile

from src.nle_integration import (
    Timeline,
    TimelineClip,
    parse_timeline_xml,
    export_fcpxml,
    EDL,
    EDLEvent,
    parse_edl,
    export_edl,
    timecode_to_seconds,
    seconds_to_timecode,
    edl_to_timeline_clips,
    TimelineManager,
    ExportManager,
    ExportCodec,
    ExportProfile,
)


class TestTimecode:
    """Tests for timecode conversion."""

    def test_timecode_to_seconds_basic(self):
        """Test basic timecode conversion."""
        result = timecode_to_seconds("00:00:01:00", 24.0)
        assert result == 1.0

    def test_timecode_to_seconds_with_frames(self):
        """Test timecode with frames."""
        result = timecode_to_seconds("00:00:01:12", 24.0)
        assert result == 1.5  # 1 second + 12/24 frames

    def test_timecode_to_seconds_complex(self):
        """Test complex timecode."""
        result = timecode_to_seconds("01:30:45:12", 24.0)
        expected = 3600 + 30 * 60 + 45 + 12 / 24
        assert abs(result - expected) < 0.001

    def test_seconds_to_timecode_basic(self):
        """Test basic seconds to timecode."""
        result = seconds_to_timecode(1.0, 24.0)
        assert result == "00:00:01:00"

    def test_seconds_to_timecode_with_frames(self):
        """Test seconds with fractional frames."""
        result = seconds_to_timecode(1.5, 24.0)
        assert result == "00:00:01:12"

    def test_timecode_roundtrip(self):
        """Test timecode roundtrip conversion."""
        original = "00:10:30:15"
        seconds = timecode_to_seconds(original, 24.0)
        result = seconds_to_timecode(seconds, 24.0)
        assert result == original


class TestTimelineClip:
    """Tests for TimelineClip dataclass."""

    def test_clip_creation(self):
        """Test clip creation."""
        clip = TimelineClip(
            name="Test Clip",
            source_path=Path("/path/to/source.mov"),
            source_in=0.0,
            source_out=10.0,
            timeline_in=0.0,
            duration=10.0,
            track_index=0,
            clip_type="video",
            effects=[],
            metadata={}
        )
        assert clip.name == "Test Clip"
        assert clip.duration == 10.0


class TestTimeline:
    """Tests for Timeline dataclass."""

    def test_timeline_creation(self):
        """Test timeline creation."""
        timeline = Timeline(
            name="Test Timeline",
            frame_rate=24.0,
            duration=60.0,
            width=1920,
            height=1080,
            clips=[],
            source_format="fcpxml"
        )
        assert timeline.name == "Test Timeline"
        assert timeline.frame_rate == 24.0


class TestEDL:
    """Tests for EDL parsing and export."""

    def test_edl_creation(self):
        """Test EDL creation."""
        edl = EDL(
            title="Test EDL",
            frame_rate=24.0,
            events=[]
        )
        assert edl.title == "Test EDL"

    def test_edl_event_creation(self):
        """Test EDL event creation."""
        event = EDLEvent(
            event_number=1,
            reel="REEL1",
            track_type="V",
            edit_type="C",
            source_in="00:00:00:00",
            source_out="00:00:10:00",
            record_in="00:00:00:00",
            record_out="00:00:10:00",
            clip_name="Test Clip",
            comments=[]
        )
        assert event.event_number == 1
        assert event.reel == "REEL1"

    def test_export_edl(self, temp_dir):
        """Test EDL export."""
        edl = EDL(
            title="Export Test",
            frame_rate=24.0,
            events=[
                EDLEvent(
                    event_number=1,
                    reel="REEL1",
                    track_type="V",
                    edit_type="C",
                    source_in="00:00:00:00",
                    source_out="00:00:10:00",
                    record_in="00:00:00:00",
                    record_out="00:00:10:00",
                    clip_name="Clip 1",
                    comments=["Test comment"]
                )
            ]
        )

        output_path = temp_dir / "test.edl"
        export_edl(edl, output_path)

        assert output_path.exists()
        content = output_path.read_text()
        assert "Export Test" in content
        assert "REEL1" in content

    def test_edl_to_timeline_clips(self):
        """Test converting EDL to timeline clips."""
        edl = EDL(
            title="Test",
            frame_rate=24.0,
            events=[
                EDLEvent(
                    event_number=1,
                    reel="REEL1",
                    track_type="V",
                    edit_type="C",
                    source_in="00:00:00:00",
                    source_out="00:00:10:00",
                    record_in="00:00:00:00",
                    record_out="00:00:10:00",
                    clip_name="Clip 1",
                    comments=[]
                )
            ]
        )

        clips = edl_to_timeline_clips(edl)
        assert len(clips) == 1
        assert clips[0]["name"] == "Clip 1"


class TestTimelineManager:
    """Tests for TimelineManager."""

    def test_manager_creation(self):
        """Test timeline manager creation."""
        manager = TimelineManager()
        assert manager is not None
        assert len(manager.timelines) == 0

    def test_get_active_timeline_empty(self):
        """Test getting active timeline when none exists."""
        manager = TimelineManager()
        assert manager.get_active_timeline() is None

    def test_get_clips_empty(self):
        """Test getting clips when no timeline."""
        manager = TimelineManager()
        clips = manager.get_clips()
        assert clips == []

    def test_get_processing_status_empty(self):
        """Test getting processing status when no timeline."""
        manager = TimelineManager()
        status = manager.get_processing_status()
        assert status == {}


class TestExportManager:
    """Tests for ExportManager."""

    def test_export_codec_enum(self):
        """Test ExportCodec enum values."""
        assert ExportCodec.PRORES_422 is not None
        assert ExportCodec.H264 is not None
        assert ExportCodec.H265 is not None

    def test_export_profile_enum(self):
        """Test ExportProfile enum values."""
        assert ExportProfile.DELIVERY is not None
        assert ExportProfile.ARCHIVE is not None
        assert ExportProfile.WEB is not None

    def test_manager_creation(self, temp_dir):
        """Test export manager creation."""
        manager = ExportManager(output_dir=temp_dir)
        assert manager is not None
