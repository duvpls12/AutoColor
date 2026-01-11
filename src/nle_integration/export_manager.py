"""
Export Manager

Handles exporting graded footage and LUTs in various formats
compatible with different NLE workflows.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Any, Callable
from enum import Enum, auto


class ExportCodec(Enum):
    """Supported export codecs."""
    PRORES_422 = auto()
    PRORES_422_HQ = auto()
    PRORES_4444 = auto()
    PRORES_4444_XQ = auto()
    DNXHD = auto()
    DNXHR_HQ = auto()
    DNXHR_HQX = auto()
    H264 = auto()
    H265 = auto()
    CINEFORM = auto()


class ExportProfile(Enum):
    """Pre-configured export profiles."""
    MLS = auto()           # MLS listings (compressed, specific dimensions)
    YOUTUBE = auto()       # YouTube (high bitrate)
    INSTAGRAM = auto()     # Instagram Reels (9:16, punchy)
    ARCHIVE = auto()       # Full quality ProRes
    PREVIEW = auto()       # Watermarked preview
    WEB = auto()           # General web delivery


@dataclass
class ExportSettings:
    """Export configuration settings."""
    codec: ExportCodec
    width: Optional[int] = None
    height: Optional[int] = None
    frame_rate: Optional[float] = None
    bitrate: Optional[int] = None
    quality: int = 85
    audio_codec: str = "aac"
    audio_bitrate: int = 256000
    add_watermark: bool = False
    watermark_text: str = "PREVIEW"
    metadata: Dict[str, str] = None


# Pre-configured export profiles
EXPORT_PROFILES: Dict[ExportProfile, ExportSettings] = {
    ExportProfile.MLS: ExportSettings(
        codec=ExportCodec.H264,
        width=1920,
        height=1080,
        bitrate=8000000,
        quality=85
    ),
    ExportProfile.YOUTUBE: ExportSettings(
        codec=ExportCodec.H264,
        width=3840,
        height=2160,
        bitrate=50000000,
        quality=90
    ),
    ExportProfile.INSTAGRAM: ExportSettings(
        codec=ExportCodec.H264,
        width=1080,
        height=1920,  # Vertical
        bitrate=10000000,
        quality=85
    ),
    ExportProfile.ARCHIVE: ExportSettings(
        codec=ExportCodec.PRORES_422_HQ,
        quality=100
    ),
    ExportProfile.PREVIEW: ExportSettings(
        codec=ExportCodec.H264,
        width=1280,
        height=720,
        bitrate=5000000,
        quality=75,
        add_watermark=True
    ),
    ExportProfile.WEB: ExportSettings(
        codec=ExportCodec.H264,
        width=1920,
        height=1080,
        bitrate=12000000,
        quality=85
    ),
}


def get_codec_settings(codec: ExportCodec) -> Dict[str, Any]:
    """
    Get FFmpeg/PyAV settings for a codec.

    Args:
        codec: Export codec

    Returns:
        Dict with codec settings
    """
    settings = {
        ExportCodec.PRORES_422: {
            'codec': 'prores_ks',
            'profile': '2',
            'pix_fmt': 'yuv422p10le'
        },
        ExportCodec.PRORES_422_HQ: {
            'codec': 'prores_ks',
            'profile': '3',
            'pix_fmt': 'yuv422p10le'
        },
        ExportCodec.PRORES_4444: {
            'codec': 'prores_ks',
            'profile': '4',
            'pix_fmt': 'yuva444p10le'
        },
        ExportCodec.PRORES_4444_XQ: {
            'codec': 'prores_ks',
            'profile': '5',
            'pix_fmt': 'yuva444p10le'
        },
        ExportCodec.DNXHD: {
            'codec': 'dnxhd',
            'profile': 'dnxhd',
            'pix_fmt': 'yuv422p'
        },
        ExportCodec.DNXHR_HQ: {
            'codec': 'dnxhd',
            'profile': 'dnxhr_hq',
            'pix_fmt': 'yuv422p'
        },
        ExportCodec.DNXHR_HQX: {
            'codec': 'dnxhd',
            'profile': 'dnxhr_hqx',
            'pix_fmt': 'yuv422p10le'
        },
        ExportCodec.H264: {
            'codec': 'libx264',
            'preset': 'medium',
            'pix_fmt': 'yuv420p'
        },
        ExportCodec.H265: {
            'codec': 'libx265',
            'preset': 'medium',
            'pix_fmt': 'yuv420p'
        },
        ExportCodec.CINEFORM: {
            'codec': 'cfhd',
            'quality': '5',
            'pix_fmt': 'yuv422p10le'
        },
    }

    return settings.get(codec, settings[ExportCodec.H264])


def get_profile_settings(profile: ExportProfile) -> ExportSettings:
    """
    Get export settings for a profile.

    Args:
        profile: Export profile

    Returns:
        ExportSettings for the profile
    """
    return EXPORT_PROFILES.get(profile, EXPORT_PROFILES[ExportProfile.WEB])


class ExportManager:
    """
    Manages video export operations.

    Handles:
    - Export to various codecs and formats
    - Batch export operations
    - Watermark addition
    - Metadata embedding
    """

    def __init__(self):
        self.jobs: List[Dict] = []
        self._cancel_flag = False

    def add_export_job(
        self,
        input_path: Path,
        output_path: Path,
        settings: ExportSettings
    ) -> int:
        """
        Add an export job to the queue.

        Args:
            input_path: Source video path
            output_path: Destination path
            settings: Export settings

        Returns:
            Job ID
        """
        job_id = len(self.jobs)
        self.jobs.append({
            'id': job_id,
            'input': input_path,
            'output': output_path,
            'settings': settings,
            'status': 'pending',
            'progress': 0.0,
            'error': None
        })
        return job_id

    def add_batch_export(
        self,
        input_directory: Path,
        output_directory: Path,
        settings: ExportSettings,
        extensions: List[str] = None
    ) -> List[int]:
        """
        Add batch export jobs for all videos in a directory.

        Args:
            input_directory: Source directory
            output_directory: Destination directory
            settings: Export settings
            extensions: File extensions to process

        Returns:
            List of job IDs
        """
        if extensions is None:
            extensions = ['.mov', '.mp4', '.mxf', '.avi', '.mkv']

        input_directory = Path(input_directory)
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        job_ids = []

        for file in input_directory.iterdir():
            if file.suffix.lower() in extensions:
                output_name = file.stem + self._get_output_extension(settings.codec)
                output_path = output_directory / output_name

                job_id = self.add_export_job(file, output_path, settings)
                job_ids.append(job_id)

        return job_ids

    def _get_output_extension(self, codec: ExportCodec) -> str:
        """Get appropriate file extension for codec."""
        prores_codecs = [
            ExportCodec.PRORES_422,
            ExportCodec.PRORES_422_HQ,
            ExportCodec.PRORES_4444,
            ExportCodec.PRORES_4444_XQ
        ]

        if codec in prores_codecs:
            return '.mov'
        elif codec in [ExportCodec.DNXHD, ExportCodec.DNXHR_HQ, ExportCodec.DNXHR_HQX]:
            return '.mxf'
        elif codec == ExportCodec.CINEFORM:
            return '.avi'
        else:
            return '.mp4'

    def process_jobs(
        self,
        progress_callback: Optional[Callable[[int, int, float], None]] = None
    ) -> Dict[int, bool]:
        """
        Process all queued export jobs.

        Args:
            progress_callback: Callback(job_id, total, progress)

        Returns:
            Dict mapping job_id to success status
        """
        results = {}
        total = len(self.jobs)

        for job in self.jobs:
            if self._cancel_flag:
                job['status'] = 'cancelled'
                results[job['id']] = False
                continue

            job['status'] = 'processing'

            try:
                self._export_single(job, progress_callback)
                job['status'] = 'complete'
                results[job['id']] = True
            except Exception as e:
                job['status'] = 'error'
                job['error'] = str(e)
                results[job['id']] = False

        return results

    def _export_single(
        self,
        job: Dict,
        progress_callback: Optional[Callable]
    ):
        """Export a single job."""
        import av

        input_path = Path(job['input'])
        output_path = Path(job['output'])
        settings = job['settings']

        # Get codec settings
        codec_settings = get_codec_settings(settings.codec)

        # Open input
        input_container = av.open(str(input_path))
        input_video = input_container.streams.video[0]

        # Determine output dimensions
        width = settings.width or input_video.width
        height = settings.height or input_video.height

        # Ensure even dimensions
        width = width if width % 2 == 0 else width + 1
        height = height if height % 2 == 0 else height + 1

        # Create output
        output_container = av.open(str(output_path), mode='w')

        output_video = output_container.add_stream(
            codec_settings['codec'],
            rate=settings.frame_rate or input_video.average_rate
        )
        output_video.width = width
        output_video.height = height
        output_video.pix_fmt = codec_settings['pix_fmt']

        # Set codec options
        if settings.codec in [ExportCodec.H264, ExportCodec.H265]:
            if settings.bitrate:
                output_video.bit_rate = settings.bitrate
            else:
                output_video.options = {
                    'crf': str(100 - settings.quality),
                    'preset': codec_settings.get('preset', 'medium')
                }

        # Process frames
        total_frames = input_video.frames or 1000
        frame_count = 0

        for packet in input_container.demux(input_video):
            for frame in packet.decode():
                # Resize if needed
                if frame.width != width or frame.height != height:
                    frame = frame.reformat(width=width, height=height)

                # Encode and write
                for out_packet in output_video.encode(frame):
                    output_container.mux(out_packet)

                frame_count += 1
                job['progress'] = frame_count / total_frames * 100

                if progress_callback and frame_count % 30 == 0:
                    progress_callback(job['id'], len(self.jobs), job['progress'])

        # Flush
        for packet in output_video.encode():
            output_container.mux(packet)

        output_container.close()
        input_container.close()

    def cancel(self):
        """Cancel processing."""
        self._cancel_flag = True

    def get_job_status(self, job_id: int) -> Optional[Dict]:
        """Get status of a specific job."""
        for job in self.jobs:
            if job['id'] == job_id:
                return job.copy()
        return None
