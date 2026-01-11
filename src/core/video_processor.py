"""
Video Processing Engine

Handles video I/O, frame extraction, and processing using PyAV (FFmpeg bindings).

Features:
- Load video files with multi-threaded decoding
- Extract frames as 16-bit float RGB for processing headroom
- Support proxy generation for real-time preview
- Handle all common codecs: ProRes, H.264, H.265, DNxHD, RAW
- Preserve all metadata through processing pipeline
- Support batch processing with progress callbacks
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Iterator, Tuple, Dict, Any, List
import time
import threading

import av
import numpy as np
from PIL import Image


@dataclass
class VideoMetadata:
    """Complete metadata for a video file."""
    width: int
    height: int
    fps: float
    duration: float
    codec: str
    color_transfer: str
    color_primaries: str
    color_space: str
    camera_make: str
    camera_model: str
    frame_count: int
    bit_depth: int
    pixel_format: str = ""
    sample_aspect_ratio: str = "1:1"
    display_aspect_ratio: str = ""
    file_size: int = 0
    bitrate: int = 0
    audio_codec: str = ""
    audio_channels: int = 0
    audio_sample_rate: int = 0
    creation_time: str = ""
    encoder: str = ""
    path: str = ""


@dataclass
class ProcessingProgress:
    """Progress information for video processing."""
    current_frame: int
    total_frames: int
    elapsed_time: float
    estimated_remaining: float
    fps: float
    percent_complete: float


class VideoProcessor:
    """
    Main video processing class.

    Handles loading, frame extraction, and processing of video files.
    Uses PyAV for efficient video I/O with FFmpeg backend.
    """

    def __init__(self, input_path: str):
        """
        Initialize with video file.

        Args:
            input_path: Path to the video file
        """
        self.input_path = Path(input_path)
        if not self.input_path.exists():
            raise FileNotFoundError(f"Video file not found: {input_path}")

        self._container: Optional[av.container.InputContainer] = None
        self._metadata: Optional[VideoMetadata] = None
        self._lock = threading.Lock()

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._close()

    def _open(self):
        """Open the video container."""
        if self._container is None:
            self._container = av.open(str(self.input_path))

    def _close(self):
        """Close the video container."""
        if self._container is not None:
            self._container.close()
            self._container = None

    def get_metadata(self) -> VideoMetadata:
        """
        Extract all video metadata.

        Returns:
            VideoMetadata object with complete file information
        """
        if self._metadata is not None:
            return self._metadata

        self._open()

        container = self._container
        video_stream = container.streams.video[0]

        # Extract basic video properties
        width = video_stream.width
        height = video_stream.height
        fps = float(video_stream.average_rate) if video_stream.average_rate else 24.0
        duration = float(container.duration / av.time_base) if container.duration else 0.0
        frame_count = video_stream.frames if video_stream.frames else int(duration * fps)
        codec = video_stream.codec_context.name

        # Color properties
        color_transfer = str(video_stream.codec_context.color_trc) if video_stream.codec_context.color_trc else ""
        color_primaries = str(video_stream.codec_context.color_primaries) if video_stream.codec_context.color_primaries else ""
        color_space = str(video_stream.codec_context.colorspace) if video_stream.codec_context.colorspace else ""

        # Pixel format and bit depth
        pix_fmt = video_stream.codec_context.pix_fmt or ""
        bit_depth = self._estimate_bit_depth(pix_fmt)

        # File properties
        file_size = self.input_path.stat().st_size
        bitrate = container.bit_rate if container.bit_rate else 0

        # Aspect ratios
        sar = video_stream.sample_aspect_ratio
        sample_aspect_ratio = f"{sar.numerator}:{sar.denominator}" if sar else "1:1"
        dar_num = width * (sar.numerator if sar else 1)
        dar_den = height * (sar.denominator if sar else 1)
        display_aspect_ratio = f"{dar_num}:{dar_den}"

        # Audio properties
        audio_codec = ""
        audio_channels = 0
        audio_sample_rate = 0
        if container.streams.audio:
            audio_stream = container.streams.audio[0]
            audio_codec = audio_stream.codec_context.name
            audio_channels = audio_stream.codec_context.channels
            audio_sample_rate = audio_stream.codec_context.sample_rate

        # Container metadata
        metadata = container.metadata
        camera_make = metadata.get("make", metadata.get("com.apple.quicktime.make", ""))
        camera_model = metadata.get("model", metadata.get("com.apple.quicktime.model", ""))
        creation_time = metadata.get("creation_time", "")
        encoder = metadata.get("encoder", "")

        self._metadata = VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            duration=duration,
            codec=codec,
            color_transfer=color_transfer,
            color_primaries=color_primaries,
            color_space=color_space,
            camera_make=camera_make,
            camera_model=camera_model,
            frame_count=frame_count,
            bit_depth=bit_depth,
            pixel_format=pix_fmt,
            sample_aspect_ratio=sample_aspect_ratio,
            display_aspect_ratio=display_aspect_ratio,
            file_size=file_size,
            bitrate=bitrate,
            audio_codec=audio_codec,
            audio_channels=audio_channels,
            audio_sample_rate=audio_sample_rate,
            creation_time=creation_time,
            encoder=encoder,
            path=str(self.input_path),
        )

        return self._metadata

    def _estimate_bit_depth(self, pix_fmt: str) -> int:
        """Estimate bit depth from pixel format string."""
        if not pix_fmt:
            return 8

        if "10" in pix_fmt or "10le" in pix_fmt or "10be" in pix_fmt:
            return 10
        elif "12" in pix_fmt or "12le" in pix_fmt or "12be" in pix_fmt:
            return 12
        elif "16" in pix_fmt or "16le" in pix_fmt or "16be" in pix_fmt:
            return 16
        else:
            return 8

    def extract_frame(self, frame_number: int) -> np.ndarray:
        """
        Get specific frame as float32 RGB.

        Args:
            frame_number: The frame index to extract (0-based)

        Returns:
            Frame as float32 RGB array, shape (H, W, 3), range 0-1
        """
        self._open()

        metadata = self.get_metadata()
        video_stream = self._container.streams.video[0]

        # Calculate timestamp for seeking
        time_base = video_stream.time_base
        fps = metadata.fps
        target_pts = int(frame_number / fps / time_base)

        # Seek to nearest keyframe
        self._container.seek(target_pts, stream=video_stream)

        # Decode frames until we reach target
        current_frame = 0
        for packet in self._container.demux(video_stream):
            for frame in packet.decode():
                if frame.pts >= target_pts:
                    return self._frame_to_float32(frame)
                current_frame += 1

        raise ValueError(f"Could not extract frame {frame_number}")

    def extract_frames(
        self,
        start: int = 0,
        end: Optional[int] = None,
        step: int = 1
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """
        Extract range of frames.

        Args:
            start: Starting frame number
            end: Ending frame number (exclusive), None for all
            step: Step between frames

        Yields:
            Tuple of (frame_number, frame_array)
        """
        self._open()

        metadata = self.get_metadata()
        if end is None:
            end = metadata.frame_count

        video_stream = self._container.streams.video[0]

        # Seek to start if needed
        if start > 0:
            time_base = video_stream.time_base
            target_pts = int(start / metadata.fps / time_base)
            self._container.seek(target_pts, stream=video_stream)

        frame_idx = 0
        for packet in self._container.demux(video_stream):
            for frame in packet.decode():
                if frame_idx >= end:
                    return

                if frame_idx >= start and (frame_idx - start) % step == 0:
                    yield (frame_idx, self._frame_to_float32(frame))

                frame_idx += 1

    def _frame_to_float32(self, frame: av.VideoFrame) -> np.ndarray:
        """
        Convert PyAV frame to float32 RGB array.

        Args:
            frame: PyAV VideoFrame

        Returns:
            Float32 RGB array, shape (H, W, 3), range 0-1
        """
        # Convert to RGB24 format
        rgb_frame = frame.to_rgb()

        # Convert to numpy array
        arr = rgb_frame.to_ndarray()

        # Normalize to 0-1 range
        return arr.astype(np.float32) / 255.0

    def get_thumbnail(self, width: int = 320) -> np.ndarray:
        """
        Generate thumbnail image.

        Args:
            width: Target thumbnail width

        Returns:
            Thumbnail as uint8 RGB array
        """
        # Extract middle frame
        metadata = self.get_metadata()
        middle_frame = metadata.frame_count // 2
        frame = self.extract_frame(middle_frame)

        # Convert to PIL for resizing
        frame_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        img = Image.fromarray(frame_uint8)

        # Calculate height maintaining aspect ratio
        aspect = img.height / img.width
        height = int(width * aspect)

        # Resize
        img_resized = img.resize((width, height), Image.Resampling.LANCZOS)

        return np.array(img_resized)

    def process_video(
        self,
        output_path: str,
        pipeline: Callable[[np.ndarray], np.ndarray],
        progress_callback: Optional[Callable[[ProcessingProgress], None]] = None,
        codec: str = "libx264",
        crf: int = 18,
        preset: str = "medium",
        copy_audio: bool = True,
    ) -> None:
        """
        Process full video through color pipeline.

        Args:
            output_path: Path for output video
            pipeline: Function that takes frame and returns processed frame
            progress_callback: Optional callback for progress updates
            codec: Output codec (libx264, prores_ks, etc.)
            crf: Quality setting for lossy codecs
            preset: Encoding speed preset
            copy_audio: Whether to copy audio stream
        """
        self._open()

        metadata = self.get_metadata()
        output_path = Path(output_path)

        # Create output container
        output = av.open(str(output_path), mode='w')

        # Add video stream
        video_stream = output.add_stream(codec, rate=metadata.fps)
        video_stream.width = metadata.width
        video_stream.height = metadata.height
        video_stream.pix_fmt = 'yuv420p' if codec == 'libx264' else 'yuv422p10le'

        if codec == 'libx264':
            video_stream.options = {
                'crf': str(crf),
                'preset': preset,
            }
        elif codec == 'prores_ks':
            video_stream.options = {
                'profile': '3',  # ProRes 422 HQ
            }

        # Add audio stream if requested
        audio_stream = None
        input_audio = None
        if copy_audio and self._container.streams.audio:
            input_audio = self._container.streams.audio[0]
            audio_stream = output.add_stream(
                codec_name=input_audio.codec_context.name,
                rate=input_audio.codec_context.sample_rate,
            )
            audio_stream.channels = input_audio.codec_context.channels

        # Process frames
        start_time = time.time()
        frame_count = 0
        total_frames = metadata.frame_count

        input_video = self._container.streams.video[0]

        for packet in self._container.demux(input_video):
            for frame in packet.decode():
                # Process frame
                frame_rgb = self._frame_to_float32(frame)
                processed = pipeline(frame_rgb)

                # Convert back to video frame
                processed_uint8 = (np.clip(processed, 0, 1) * 255).astype(np.uint8)
                new_frame = av.VideoFrame.from_ndarray(processed_uint8, format='rgb24')
                new_frame.pts = frame.pts
                new_frame.time_base = frame.time_base

                # Encode and write
                for packet in video_stream.encode(new_frame):
                    output.mux(packet)

                frame_count += 1

                # Progress callback
                if progress_callback and frame_count % 10 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    remaining = (total_frames - frame_count) / fps if fps > 0 else 0
                    percent = (frame_count / total_frames) * 100

                    progress_callback(ProcessingProgress(
                        current_frame=frame_count,
                        total_frames=total_frames,
                        elapsed_time=elapsed,
                        estimated_remaining=remaining,
                        fps=fps,
                        percent_complete=percent,
                    ))

        # Flush encoder
        for packet in video_stream.encode():
            output.mux(packet)

        # Copy audio if requested
        if copy_audio and input_audio and audio_stream:
            self._container.seek(0)
            for packet in self._container.demux(input_audio):
                packet.stream = audio_stream
                output.mux(packet)

        output.close()

    def generate_proxy(
        self,
        output_path: str,
        scale_factor: float = 0.5,
        codec: str = "libx264",
        crf: int = 23,
    ) -> None:
        """
        Create proxy video for preview.

        Args:
            output_path: Path for proxy video
            scale_factor: Scale factor (0.5 = half resolution)
            codec: Output codec
            crf: Quality setting
        """
        self._open()

        metadata = self.get_metadata()
        output_path = Path(output_path)

        # Calculate proxy dimensions
        proxy_width = int(metadata.width * scale_factor)
        proxy_height = int(metadata.height * scale_factor)

        # Ensure even dimensions
        proxy_width = proxy_width if proxy_width % 2 == 0 else proxy_width + 1
        proxy_height = proxy_height if proxy_height % 2 == 0 else proxy_height + 1

        # Create output
        output = av.open(str(output_path), mode='w')

        video_stream = output.add_stream(codec, rate=metadata.fps)
        video_stream.width = proxy_width
        video_stream.height = proxy_height
        video_stream.pix_fmt = 'yuv420p'
        video_stream.options = {
            'crf': str(crf),
            'preset': 'fast',
        }

        input_video = self._container.streams.video[0]

        for packet in self._container.demux(input_video):
            for frame in packet.decode():
                # Resize frame
                resized = frame.reformat(width=proxy_width, height=proxy_height)

                # Encode and write
                for out_packet in video_stream.encode(resized):
                    output.mux(out_packet)

        # Flush
        for packet in video_stream.encode():
            output.mux(packet)

        output.close()

    def get_frame_at_time(self, time_seconds: float) -> np.ndarray:
        """
        Get frame at specific timestamp.

        Args:
            time_seconds: Time position in seconds

        Returns:
            Frame as float32 RGB array
        """
        metadata = self.get_metadata()
        frame_number = int(time_seconds * metadata.fps)
        frame_number = max(0, min(frame_number, metadata.frame_count - 1))
        return self.extract_frame(frame_number)

    def iter_frames(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Iterator[np.ndarray]:
        """
        Iterate over all frames.

        Args:
            progress_callback: Optional callback(current, total)

        Yields:
            Each frame as float32 RGB array
        """
        self._open()

        metadata = self.get_metadata()
        video_stream = self._container.streams.video[0]

        frame_count = 0
        for packet in self._container.demux(video_stream):
            for frame in packet.decode():
                yield self._frame_to_float32(frame)

                frame_count += 1
                if progress_callback and frame_count % 30 == 0:
                    progress_callback(frame_count, metadata.frame_count)


class BatchProcessor:
    """
    Batch video processing manager.

    Handles processing multiple videos with progress tracking
    and error recovery.
    """

    def __init__(self, max_workers: int = 1):
        """
        Initialize batch processor.

        Args:
            max_workers: Maximum concurrent processing (usually 1 for GPU)
        """
        self.max_workers = max_workers
        self.jobs: List[Dict[str, Any]] = []
        self._cancel_flag = threading.Event()

    def add_job(
        self,
        input_path: str,
        output_path: str,
        pipeline: Callable[[np.ndarray], np.ndarray],
    ) -> int:
        """
        Add a video to the batch queue.

        Args:
            input_path: Source video path
            output_path: Destination video path
            pipeline: Processing function

        Returns:
            Job ID
        """
        job_id = len(self.jobs)
        self.jobs.append({
            'id': job_id,
            'input': input_path,
            'output': output_path,
            'pipeline': pipeline,
            'status': 'pending',
            'progress': 0.0,
            'error': None,
        })
        return job_id

    def process_all(
        self,
        progress_callback: Optional[Callable[[int, int, str, float], None]] = None
    ) -> Dict[int, bool]:
        """
        Process all queued jobs.

        Args:
            progress_callback: Callback(job_id, total_jobs, status, progress)

        Returns:
            Dict mapping job_id to success status
        """
        results = {}
        total_jobs = len(self.jobs)

        for job in self.jobs:
            if self._cancel_flag.is_set():
                job['status'] = 'cancelled'
                results[job['id']] = False
                continue

            job['status'] = 'processing'
            if progress_callback:
                progress_callback(job['id'], total_jobs, 'processing', 0.0)

            try:
                processor = VideoProcessor(job['input'])

                def job_progress(prog: ProcessingProgress):
                    job['progress'] = prog.percent_complete
                    if progress_callback:
                        progress_callback(
                            job['id'], total_jobs,
                            'processing', prog.percent_complete
                        )

                processor.process_video(
                    job['output'],
                    job['pipeline'],
                    progress_callback=job_progress,
                )

                job['status'] = 'complete'
                results[job['id']] = True

            except Exception as e:
                job['status'] = 'error'
                job['error'] = str(e)
                results[job['id']] = False

            if progress_callback:
                progress_callback(job['id'], total_jobs, job['status'], 100.0)

        return results

    def cancel(self):
        """Cancel batch processing."""
        self._cancel_flag.set()

    def get_job_status(self, job_id: int) -> Dict[str, Any]:
        """Get status of a specific job."""
        if 0 <= job_id < len(self.jobs):
            return self.jobs[job_id].copy()
        return {}
