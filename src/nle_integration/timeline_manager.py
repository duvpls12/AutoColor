"""
Timeline Manager

Handles timeline reconstruction, clip management, and
round-tripping between NLEs.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Any, Callable

from .xml_parser import Timeline, TimelineClip, parse_timeline_xml
from .edl_parser import EDL, parse_edl, edl_to_timeline_clips


@dataclass
class ProcessedClip:
    """A clip that has been processed through the grading pipeline."""
    original_clip: TimelineClip
    graded_path: Optional[Path]
    lut_path: Optional[Path]
    status: str  # "pending", "processing", "complete", "error"
    error_message: Optional[str] = None
    processing_time: float = 0.0


@dataclass
class ManagedTimeline:
    """A timeline being managed for grading."""
    source_path: Path
    timeline: Timeline
    processed_clips: List[ProcessedClip] = field(default_factory=list)
    output_directory: Optional[Path] = None


class TimelineManager:
    """
    Manages NLE timelines for color grading workflows.

    Handles:
    - Timeline import from various formats
    - Clip extraction and tracking
    - Graded media management
    - Timeline export with graded clips
    """

    def __init__(self):
        self.timelines: Dict[str, ManagedTimeline] = {}
        self._active_timeline: Optional[str] = None

    def import_timeline(
        self,
        filepath: Path,
        output_directory: Optional[Path] = None
    ) -> ManagedTimeline:
        """
        Import a timeline from XML or EDL.

        Args:
            filepath: Path to timeline file
            output_directory: Where to save graded clips

        Returns:
            ManagedTimeline object
        """
        filepath = Path(filepath)

        # Detect format and parse
        if filepath.suffix.lower() == '.edl':
            edl = parse_edl(filepath)
            timeline = self._edl_to_timeline(edl, filepath)
        else:
            timeline = parse_timeline_xml(filepath)

        # Create managed timeline
        managed = ManagedTimeline(
            source_path=filepath,
            timeline=timeline,
            output_directory=output_directory or filepath.parent / "graded"
        )

        # Create processed clip entries
        for clip in timeline.clips:
            managed.processed_clips.append(ProcessedClip(
                original_clip=clip,
                graded_path=None,
                lut_path=None,
                status="pending"
            ))

        # Store and set as active
        timeline_id = filepath.stem
        self.timelines[timeline_id] = managed
        self._active_timeline = timeline_id

        return managed

    def _edl_to_timeline(self, edl: EDL, filepath: Path) -> Timeline:
        """Convert EDL to Timeline format."""
        clip_data = edl_to_timeline_clips(edl)

        clips = []
        for cd in clip_data:
            clips.append(TimelineClip(
                name=cd['name'],
                source_path=None,  # EDL doesn't include full paths
                source_in=cd['source_in'],
                source_out=cd['source_out'],
                timeline_in=cd['timeline_in'],
                duration=cd['timeline_out'] - cd['timeline_in'],
                track_index=0,
                clip_type="video",
                effects=[],
                metadata={'reel': cd['reel']}
            ))

        # Calculate duration
        duration = max(c.timeline_in + c.duration for c in clips) if clips else 0

        return Timeline(
            name=edl.title,
            frame_rate=edl.frame_rate,
            duration=duration,
            width=1920,
            height=1080,
            clips=clips,
            source_format="edl"
        )

    def get_active_timeline(self) -> Optional[ManagedTimeline]:
        """Get the currently active timeline."""
        if self._active_timeline:
            return self.timelines.get(self._active_timeline)
        return None

    def get_clips(self) -> List[TimelineClip]:
        """Get all clips from the active timeline."""
        timeline = self.get_active_timeline()
        if timeline:
            return timeline.timeline.clips
        return []

    def get_unique_sources(self) -> List[Path]:
        """Get unique source files from the active timeline."""
        clips = self.get_clips()
        sources = set()

        for clip in clips:
            if clip.source_path:
                sources.add(clip.source_path)

        return list(sources)

    def mark_clip_processed(
        self,
        clip_index: int,
        graded_path: Optional[Path] = None,
        lut_path: Optional[Path] = None
    ):
        """Mark a clip as processed."""
        timeline = self.get_active_timeline()
        if timeline and 0 <= clip_index < len(timeline.processed_clips):
            pc = timeline.processed_clips[clip_index]
            pc.graded_path = graded_path
            pc.lut_path = lut_path
            pc.status = "complete"

    def mark_clip_error(self, clip_index: int, error: str):
        """Mark a clip as having an error."""
        timeline = self.get_active_timeline()
        if timeline and 0 <= clip_index < len(timeline.processed_clips):
            pc = timeline.processed_clips[clip_index]
            pc.status = "error"
            pc.error_message = error

    def get_processing_status(self) -> Dict[str, int]:
        """Get overall processing status counts."""
        timeline = self.get_active_timeline()
        if not timeline:
            return {}

        status_counts = {
            "pending": 0,
            "processing": 0,
            "complete": 0,
            "error": 0
        }

        for pc in timeline.processed_clips:
            status_counts[pc.status] = status_counts.get(pc.status, 0) + 1

        return status_counts

    def export_timeline(
        self,
        output_path: Path,
        export_format: str = "auto",
        include_graded: bool = True,
        include_luts: bool = False
    ) -> Path:
        """
        Export the timeline with graded clips.

        Args:
            output_path: Output file path
            export_format: "fcpxml", "premiere", "edl", or "auto"
            include_graded: Replace clips with graded versions
            include_luts: Include LUT references instead of graded clips

        Returns:
            Path to exported file
        """
        timeline = self.get_active_timeline()
        if not timeline:
            raise ValueError("No active timeline")

        output_path = Path(output_path)

        # Auto-detect format from extension
        if export_format == "auto":
            if output_path.suffix.lower() == '.edl':
                export_format = "edl"
            elif output_path.suffix.lower() in ['.fcpxml', '.xml']:
                export_format = "fcpxml"
            else:
                export_format = "fcpxml"

        # Build graded clips mapping
        graded_mapping = {}
        for pc in timeline.processed_clips:
            if pc.status == "complete":
                if include_luts and pc.lut_path:
                    graded_mapping[pc.original_clip.name] = pc.lut_path
                elif include_graded and pc.graded_path:
                    graded_mapping[pc.original_clip.name] = pc.graded_path

        # Export based on format
        if export_format == "fcpxml":
            from .xml_parser import export_fcpxml
            export_fcpxml(timeline.timeline, output_path, graded_mapping)
        elif export_format == "edl":
            from .edl_parser import export_edl, EDL, EDLEvent
            from .edl_parser import seconds_to_timecode

            events = []
            for i, clip in enumerate(timeline.timeline.clips):
                events.append(EDLEvent(
                    event_number=i + 1,
                    reel=graded_mapping.get(clip.name, "AX").stem if clip.name in graded_mapping else "AX",
                    track_type="V",
                    edit_type="C",
                    source_in=seconds_to_timecode(clip.source_in, timeline.timeline.frame_rate),
                    source_out=seconds_to_timecode(clip.source_out, timeline.timeline.frame_rate),
                    record_in=seconds_to_timecode(clip.timeline_in, timeline.timeline.frame_rate),
                    record_out=seconds_to_timecode(clip.timeline_in + clip.duration, timeline.timeline.frame_rate),
                    clip_name=clip.name,
                    comments=[]
                ))

            edl = EDL(
                title=timeline.timeline.name + " (Graded)",
                frame_rate=timeline.timeline.frame_rate,
                events=events
            )
            export_edl(edl, output_path)

        return output_path

    def process_all_clips(
        self,
        process_func: Callable[[TimelineClip], Optional[Path]],
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ):
        """
        Process all clips in the active timeline.

        Args:
            process_func: Function that processes a clip and returns graded path
            progress_callback: Optional callback(current, total, status)
        """
        timeline = self.get_active_timeline()
        if not timeline:
            return

        total = len(timeline.processed_clips)

        for i, pc in enumerate(timeline.processed_clips):
            if progress_callback:
                progress_callback(i, total, f"Processing {pc.original_clip.name}")

            pc.status = "processing"

            try:
                graded_path = process_func(pc.original_clip)
                pc.graded_path = graded_path
                pc.status = "complete"
            except Exception as e:
                pc.status = "error"
                pc.error_message = str(e)

        if progress_callback:
            progress_callback(total, total, "Complete")
