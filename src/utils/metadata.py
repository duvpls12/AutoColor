"""
Metadata Extraction and Management

Handles video file metadata extraction and preservation.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Any, List
from datetime import datetime
import json


@dataclass
class VideoMetadata:
    """Comprehensive video file metadata."""
    # Basic info
    filename: str = ""
    filepath: str = ""
    file_size: int = 0
    creation_date: Optional[datetime] = None
    modification_date: Optional[datetime] = None

    # Video properties
    width: int = 0
    height: int = 0
    frame_rate: float = 0.0
    duration: float = 0.0
    frame_count: int = 0
    codec: str = ""
    pixel_format: str = ""
    bit_depth: int = 8
    color_space: str = ""
    color_primaries: str = ""
    color_transfer: str = ""

    # Audio properties
    audio_codec: str = ""
    audio_channels: int = 0
    audio_sample_rate: int = 0

    # Camera/Recording info
    camera_make: str = ""
    camera_model: str = ""
    lens_info: str = ""
    iso: Optional[int] = None
    shutter_speed: str = ""
    aperture: str = ""
    white_balance: str = ""
    recording_mode: str = ""

    # GPS/Location
    gps_latitude: Optional[float] = None
    gps_longitude: Optional[float] = None
    location_name: str = ""

    # Custom metadata
    custom: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary."""
        data = {
            "filename": self.filename,
            "filepath": self.filepath,
            "file_size": self.file_size,
            "creation_date": self.creation_date.isoformat() if self.creation_date else None,
            "modification_date": self.modification_date.isoformat() if self.modification_date else None,
            "width": self.width,
            "height": self.height,
            "frame_rate": self.frame_rate,
            "duration": self.duration,
            "frame_count": self.frame_count,
            "codec": self.codec,
            "pixel_format": self.pixel_format,
            "bit_depth": self.bit_depth,
            "color_space": self.color_space,
            "color_primaries": self.color_primaries,
            "color_transfer": self.color_transfer,
            "audio_codec": self.audio_codec,
            "audio_channels": self.audio_channels,
            "audio_sample_rate": self.audio_sample_rate,
            "camera_make": self.camera_make,
            "camera_model": self.camera_model,
            "lens_info": self.lens_info,
            "iso": self.iso,
            "shutter_speed": self.shutter_speed,
            "aperture": self.aperture,
            "white_balance": self.white_balance,
            "recording_mode": self.recording_mode,
            "gps_latitude": self.gps_latitude,
            "gps_longitude": self.gps_longitude,
            "location_name": self.location_name,
            "custom": self.custom
        }
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VideoMetadata':
        """Create metadata from dictionary."""
        # Handle datetime conversion
        creation_date = None
        if data.get("creation_date"):
            creation_date = datetime.fromisoformat(data["creation_date"])

        modification_date = None
        if data.get("modification_date"):
            modification_date = datetime.fromisoformat(data["modification_date"])

        return cls(
            filename=data.get("filename", ""),
            filepath=data.get("filepath", ""),
            file_size=data.get("file_size", 0),
            creation_date=creation_date,
            modification_date=modification_date,
            width=data.get("width", 0),
            height=data.get("height", 0),
            frame_rate=data.get("frame_rate", 0.0),
            duration=data.get("duration", 0.0),
            frame_count=data.get("frame_count", 0),
            codec=data.get("codec", ""),
            pixel_format=data.get("pixel_format", ""),
            bit_depth=data.get("bit_depth", 8),
            color_space=data.get("color_space", ""),
            color_primaries=data.get("color_primaries", ""),
            color_transfer=data.get("color_transfer", ""),
            audio_codec=data.get("audio_codec", ""),
            audio_channels=data.get("audio_channels", 0),
            audio_sample_rate=data.get("audio_sample_rate", 0),
            camera_make=data.get("camera_make", ""),
            camera_model=data.get("camera_model", ""),
            lens_info=data.get("lens_info", ""),
            iso=data.get("iso"),
            shutter_speed=data.get("shutter_speed", ""),
            aperture=data.get("aperture", ""),
            white_balance=data.get("white_balance", ""),
            recording_mode=data.get("recording_mode", ""),
            gps_latitude=data.get("gps_latitude"),
            gps_longitude=data.get("gps_longitude"),
            location_name=data.get("location_name", ""),
            custom=data.get("custom", {})
        )


def extract_metadata(filepath: Path) -> VideoMetadata:
    """
    Extract metadata from a video file.

    Args:
        filepath: Path to video file

    Returns:
        VideoMetadata object
    """
    import os

    filepath = Path(filepath)
    metadata = VideoMetadata(
        filename=filepath.name,
        filepath=str(filepath),
        file_size=filepath.stat().st_size if filepath.exists() else 0
    )

    # Get file dates
    if filepath.exists():
        stat = filepath.stat()
        metadata.modification_date = datetime.fromtimestamp(stat.st_mtime)
        # Creation time may not be available on all systems
        try:
            metadata.creation_date = datetime.fromtimestamp(stat.st_ctime)
        except Exception:
            pass

    # Extract video properties using PyAV
    try:
        import av
        with av.open(str(filepath)) as container:
            # Video stream
            if container.streams.video:
                video_stream = container.streams.video[0]
                metadata.width = video_stream.width
                metadata.height = video_stream.height
                metadata.codec = video_stream.codec.name
                metadata.pixel_format = video_stream.format.name if video_stream.format else ""

                # Frame rate
                if video_stream.average_rate:
                    metadata.frame_rate = float(video_stream.average_rate)
                elif video_stream.rate:
                    metadata.frame_rate = float(video_stream.rate)

                # Duration and frame count
                if container.duration:
                    metadata.duration = container.duration / av.time_base
                metadata.frame_count = video_stream.frames or 0

                # Color info from codec context
                ctx = video_stream.codec_context
                if hasattr(ctx, 'color_primaries'):
                    metadata.color_primaries = str(ctx.color_primaries)
                if hasattr(ctx, 'color_trc'):
                    metadata.color_transfer = str(ctx.color_trc)
                if hasattr(ctx, 'colorspace'):
                    metadata.color_space = str(ctx.colorspace)

            # Audio stream
            if container.streams.audio:
                audio_stream = container.streams.audio[0]
                metadata.audio_codec = audio_stream.codec.name
                metadata.audio_channels = audio_stream.channels
                metadata.audio_sample_rate = audio_stream.rate

            # Container metadata
            if container.metadata:
                meta = container.metadata
                metadata.camera_make = meta.get('make', '')
                metadata.camera_model = meta.get('model', '')
                metadata.creation_date = _parse_metadata_date(
                    meta.get('creation_time', '')
                ) or metadata.creation_date

    except ImportError:
        print("Warning: PyAV not available for metadata extraction")
    except Exception as e:
        print(f"Warning: Could not extract video metadata: {e}")

    return metadata


def _parse_metadata_date(date_str: str) -> Optional[datetime]:
    """Parse various date formats from metadata."""
    if not date_str:
        return None

    formats = [
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y:%m:%d %H:%M:%S",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    return None


def save_metadata_sidecar(
    metadata: VideoMetadata,
    filepath: Optional[Path] = None
) -> Path:
    """
    Save metadata to a sidecar JSON file.

    Args:
        metadata: Metadata to save
        filepath: Optional path, defaults to video path + .meta.json

    Returns:
        Path to sidecar file
    """
    if filepath is None:
        filepath = Path(metadata.filepath).with_suffix('.meta.json')
    else:
        filepath = Path(filepath)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(metadata.to_dict(), f, indent=2, default=str)

    return filepath


def load_metadata_sidecar(filepath: Path) -> Optional[VideoMetadata]:
    """
    Load metadata from a sidecar JSON file.

    Args:
        filepath: Path to sidecar file

    Returns:
        VideoMetadata if found, None otherwise
    """
    filepath = Path(filepath)

    # Try .meta.json sidecar
    sidecar_path = filepath.with_suffix('.meta.json')
    if not sidecar_path.exists():
        # Try appending to full name
        sidecar_path = Path(str(filepath) + '.meta.json')

    if not sidecar_path.exists():
        return None

    try:
        with open(sidecar_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return VideoMetadata.from_dict(data)
    except Exception as e:
        print(f"Warning: Could not load metadata sidecar: {e}")
        return None


def format_duration(seconds: float) -> str:
    """Format duration in seconds to HH:MM:SS.mmm."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
    else:
        return f"{minutes:02d}:{secs:06.3f}"


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def format_resolution(width: int, height: int) -> str:
    """Format resolution with common name if applicable."""
    common_resolutions = {
        (1920, 1080): "1080p",
        (3840, 2160): "4K UHD",
        (4096, 2160): "4K DCI",
        (1280, 720): "720p",
        (2560, 1440): "1440p",
        (7680, 4320): "8K UHD",
    }

    name = common_resolutions.get((width, height), "")
    if name:
        return f"{width}x{height} ({name})"
    return f"{width}x{height}"
