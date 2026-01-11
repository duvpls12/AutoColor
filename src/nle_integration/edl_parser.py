"""
EDL (Edit Decision List) Parsing

Supports CMX 3600 EDL format, the industry standard for
edit decision lists used in professional post-production.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import re


@dataclass
class EDLEvent:
    """A single edit event in an EDL."""
    event_number: int
    reel: str
    track_type: str          # "V" for video, "A" for audio, etc.
    edit_type: str           # "C" for cut, "D" for dissolve, etc.
    source_in: str           # Source timecode in
    source_out: str          # Source timecode out
    record_in: str           # Record/timeline timecode in
    record_out: str          # Record/timeline timecode out
    clip_name: Optional[str]
    comments: List[str]


@dataclass
class EDL:
    """Parsed EDL structure."""
    title: str
    frame_rate: float
    events: List[EDLEvent]


def parse_edl(filepath: Path) -> EDL:
    """
    Parse a CMX 3600 EDL file.

    Args:
        filepath: Path to EDL file

    Returns:
        Parsed EDL object
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"EDL file not found: {filepath}")

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    title = "Untitled"
    frame_rate = 24.0
    events = []
    current_event = None
    comments = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Parse TITLE
        if line.upper().startswith('TITLE:'):
            title = line[6:].strip()
            continue

        # Parse FCM (Frame Code Mode)
        if line.upper().startswith('FCM:'):
            fcm = line[4:].strip().upper()
            if fcm == 'NON-DROP FRAME':
                frame_rate = 24.0
            elif fcm == 'DROP FRAME':
                frame_rate = 29.97
            continue

        # Parse event line
        event_match = re.match(
            r'(\d+)\s+(\S+)\s+([AVB]\d*)\s+([CDW])\s+'
            r'(\d{2}:\d{2}:\d{2}:\d{2})\s+'
            r'(\d{2}:\d{2}:\d{2}:\d{2})\s+'
            r'(\d{2}:\d{2}:\d{2}:\d{2})\s+'
            r'(\d{2}:\d{2}:\d{2}:\d{2})',
            line
        )

        if event_match:
            # Save previous event if exists
            if current_event:
                current_event.comments = comments
                events.append(current_event)
                comments = []

            current_event = EDLEvent(
                event_number=int(event_match.group(1)),
                reel=event_match.group(2),
                track_type=event_match.group(3),
                edit_type=event_match.group(4),
                source_in=event_match.group(5),
                source_out=event_match.group(6),
                record_in=event_match.group(7),
                record_out=event_match.group(8),
                clip_name=None,
                comments=[]
            )
            continue

        # Parse comment/clip name
        if line.startswith('*'):
            comment = line[1:].strip()
            comments.append(comment)

            # Check for clip name patterns
            from_clip = re.match(r'FROM CLIP NAME:\s*(.+)', comment, re.I)
            if from_clip and current_event:
                current_event.clip_name = from_clip.group(1).strip()
            continue

        # Alternative clip name format
        if line.upper().startswith('FROM CLIP NAME:'):
            name = line[15:].strip()
            if current_event:
                current_event.clip_name = name

    # Don't forget last event
    if current_event:
        current_event.comments = comments
        events.append(current_event)

    return EDL(
        title=title,
        frame_rate=frame_rate,
        events=events
    )


def timecode_to_seconds(timecode: str, frame_rate: float = 24.0) -> float:
    """
    Convert SMPTE timecode to seconds.

    Args:
        timecode: Timecode string (HH:MM:SS:FF)
        frame_rate: Frame rate for frame-to-second conversion

    Returns:
        Time in seconds
    """
    match = re.match(r'(\d{2}):(\d{2}):(\d{2}):(\d{2})', timecode)
    if not match:
        return 0.0

    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    frames = int(match.group(4))

    total_seconds = hours * 3600 + minutes * 60 + seconds + frames / frame_rate
    return total_seconds


def seconds_to_timecode(seconds: float, frame_rate: float = 24.0) -> str:
    """
    Convert seconds to SMPTE timecode.

    Args:
        seconds: Time in seconds
        frame_rate: Frame rate

    Returns:
        Timecode string (HH:MM:SS:FF)
    """
    total_frames = int(seconds * frame_rate)
    frames = total_frames % int(frame_rate)
    total_seconds = total_frames // int(frame_rate)
    secs = total_seconds % 60
    total_minutes = total_seconds // 60
    mins = total_minutes % 60
    hours = total_minutes // 60

    return f"{hours:02d}:{mins:02d}:{secs:02d}:{frames:02d}"


def export_edl(
    edl: EDL,
    output_path: Path,
    title: Optional[str] = None
) -> None:
    """
    Export EDL to CMX 3600 format.

    Args:
        edl: EDL to export
        output_path: Output file path
        title: Optional new title
    """
    output_path = Path(output_path)

    lines = []

    # Header
    lines.append(f"TITLE: {title or edl.title}")
    lines.append("")

    # FCM (Frame Code Mode)
    if edl.frame_rate == 29.97:
        lines.append("FCM: DROP FRAME")
    else:
        lines.append("FCM: NON-DROP FRAME")
    lines.append("")

    # Events
    for event in edl.events:
        # Main event line
        event_line = (
            f"{event.event_number:03d}  {event.reel:<8} {event.track_type:4} "
            f"{event.edit_type}    "
            f"{event.source_in} {event.source_out} "
            f"{event.record_in} {event.record_out}"
        )
        lines.append(event_line)

        # Clip name
        if event.clip_name:
            lines.append(f"* FROM CLIP NAME: {event.clip_name}")

        # Comments
        for comment in event.comments:
            if not comment.upper().startswith('FROM CLIP NAME'):
                lines.append(f"* {comment}")

        lines.append("")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def edl_to_timeline_clips(edl: EDL) -> List[dict]:
    """
    Convert EDL events to a standardized clip format.

    Args:
        edl: Parsed EDL

    Returns:
        List of clip dictionaries
    """
    clips = []

    for event in edl.events:
        # Only process video events
        if not event.track_type.startswith('V'):
            continue

        clips.append({
            'name': event.clip_name or f"Event {event.event_number}",
            'reel': event.reel,
            'source_in': timecode_to_seconds(event.source_in, edl.frame_rate),
            'source_out': timecode_to_seconds(event.source_out, edl.frame_rate),
            'timeline_in': timecode_to_seconds(event.record_in, edl.frame_rate),
            'timeline_out': timecode_to_seconds(event.record_out, edl.frame_rate),
            'edit_type': event.edit_type,
        })

    return clips
