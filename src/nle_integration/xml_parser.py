"""
NLE XML Timeline Parsing

Supports parsing timeline XML from:
- Final Cut Pro X (FCPXML)
- Adobe Premiere Pro (XML)
- DaVinci Resolve (XML)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Any
from xml.etree import ElementTree as ET
import re


@dataclass
class TimelineClip:
    """A clip in the timeline."""
    name: str
    source_path: Optional[Path]
    source_in: float      # Source timecode in (seconds)
    source_out: float     # Source timecode out (seconds)
    timeline_in: float    # Position in timeline (seconds)
    duration: float       # Duration in seconds
    track_index: int
    clip_type: str        # "video", "audio", "compound"
    effects: List[str]
    metadata: Dict[str, Any]


@dataclass
class Timeline:
    """Parsed timeline structure."""
    name: str
    frame_rate: float
    duration: float
    width: int
    height: int
    clips: List[TimelineClip]
    source_format: str  # "fcpxml", "premiere", "resolve"


def parse_timeline_xml(filepath: Path) -> Timeline:
    """
    Parse a timeline XML file.

    Automatically detects format (FCPXML, Premiere, Resolve).

    Args:
        filepath: Path to XML file

    Returns:
        Parsed Timeline object
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Timeline file not found: {filepath}")

    # Read and parse XML
    tree = ET.parse(filepath)
    root = tree.getroot()

    # Detect format
    if root.tag == 'fcpxml':
        return _parse_fcpxml(root, filepath)
    elif root.tag == 'xmeml' or _is_premiere_xml(root):
        return _parse_premiere_xml(root, filepath)
    else:
        # Try to auto-detect
        return _parse_generic_xml(root, filepath)


def _is_premiere_xml(root: ET.Element) -> bool:
    """Check if XML appears to be Premiere format."""
    # Premiere XMLs often have 'xmeml' root or 'project' tag
    return root.tag == 'xmeml' or root.find('.//project') is not None


def _parse_fcpxml(root: ET.Element, filepath: Path) -> Timeline:
    """Parse Final Cut Pro X XML."""
    clips = []

    # Get timeline info from project or event
    project = root.find('.//project')
    sequence = root.find('.//sequence')

    name = "Untitled"
    frame_rate = 24.0
    width = 1920
    height = 1080
    duration = 0.0

    if project is not None:
        name = project.get('name', 'Untitled')

    if sequence is not None:
        # Parse format info
        format_elem = sequence.find('format')
        if format_elem is not None:
            fmt = format_elem.get('format', '')
            # Extract resolution from format string if present
            res_match = re.search(r'(\d+)x(\d+)', fmt)
            if res_match:
                width = int(res_match.group(1))
                height = int(res_match.group(2))

        # Get frame rate
        rate_elem = sequence.find('.//rate')
        if rate_elem is not None:
            tb = rate_elem.find('timebase')
            ntsc = rate_elem.find('ntsc')
            if tb is not None:
                frame_rate = float(tb.text)
                if ntsc is not None and ntsc.text == 'TRUE':
                    frame_rate = frame_rate * 1000 / 1001

    # Parse clips
    for clip_elem in root.findall('.//clip'):
        clip = _parse_fcpxml_clip(clip_elem)
        if clip:
            clips.append(clip)

    # Also check asset-clip elements
    for asset_clip in root.findall('.//asset-clip'):
        clip = _parse_fcpxml_asset_clip(asset_clip)
        if clip:
            clips.append(clip)

    # Calculate total duration
    if clips:
        duration = max(c.timeline_in + c.duration for c in clips)

    return Timeline(
        name=name,
        frame_rate=frame_rate,
        duration=duration,
        width=width,
        height=height,
        clips=clips,
        source_format="fcpxml"
    )


def _parse_fcpxml_clip(clip_elem: ET.Element) -> Optional[TimelineClip]:
    """Parse an FCPXML clip element."""
    name = clip_elem.get('name', 'Unnamed')

    # Get timing attributes
    offset = _parse_fcpxml_time(clip_elem.get('offset', '0s'))
    duration = _parse_fcpxml_time(clip_elem.get('duration', '0s'))
    start = _parse_fcpxml_time(clip_elem.get('start', '0s'))

    # Find source file reference
    source_path = None
    ref = clip_elem.get('ref')
    if ref:
        # Would need to look up asset by ref ID
        pass

    video_elem = clip_elem.find('.//video')

    return TimelineClip(
        name=name,
        source_path=source_path,
        source_in=start,
        source_out=start + duration,
        timeline_in=offset,
        duration=duration,
        track_index=0,
        clip_type="video" if video_elem is not None else "audio",
        effects=[],
        metadata={}
    )


def _parse_fcpxml_asset_clip(asset_elem: ET.Element) -> Optional[TimelineClip]:
    """Parse an FCPXML asset-clip element."""
    name = asset_elem.get('name', 'Unnamed')
    ref = asset_elem.get('ref', '')

    offset = _parse_fcpxml_time(asset_elem.get('offset', '0s'))
    duration = _parse_fcpxml_time(asset_elem.get('duration', '0s'))
    start = _parse_fcpxml_time(asset_elem.get('start', '0s'))

    return TimelineClip(
        name=name,
        source_path=None,  # Would need asset lookup
        source_in=start,
        source_out=start + duration,
        timeline_in=offset,
        duration=duration,
        track_index=0,
        clip_type="video",
        effects=[],
        metadata={'ref': ref}
    )


def _parse_fcpxml_time(time_str: str) -> float:
    """Parse FCPXML time string to seconds."""
    if not time_str:
        return 0.0

    # Handle rational time (e.g., "86486400/24000s")
    if '/' in time_str:
        match = re.match(r'(\d+)/(\d+)s?', time_str)
        if match:
            num = int(match.group(1))
            den = int(match.group(2))
            return num / den

    # Handle simple seconds (e.g., "10s")
    match = re.match(r'([\d.]+)s?', time_str)
    if match:
        return float(match.group(1))

    return 0.0


def _parse_premiere_xml(root: ET.Element, filepath: Path) -> Timeline:
    """Parse Adobe Premiere Pro XML."""
    clips = []

    # Find sequence
    sequence = root.find('.//sequence')

    name = "Untitled"
    frame_rate = 24.0
    width = 1920
    height = 1080
    duration = 0.0

    if sequence is not None:
        name = sequence.findtext('name', 'Untitled')

        # Get rate
        rate = sequence.find('.//rate')
        if rate is not None:
            tb = rate.findtext('timebase', '24')
            frame_rate = float(tb)
            if rate.findtext('ntsc') == 'TRUE':
                frame_rate = frame_rate * 1000 / 1001

        # Get duration
        dur_elem = sequence.find('duration')
        if dur_elem is not None and dur_elem.text:
            duration = float(dur_elem.text) / frame_rate

        # Parse video tracks
        for track in sequence.findall('.//track'):
            track_clips = _parse_premiere_track(track, frame_rate)
            clips.extend(track_clips)

    return Timeline(
        name=name,
        frame_rate=frame_rate,
        duration=duration,
        width=width,
        height=height,
        clips=clips,
        source_format="premiere"
    )


def _parse_premiere_track(track: ET.Element, frame_rate: float) -> List[TimelineClip]:
    """Parse a Premiere track element."""
    clips = []

    for clip_item in track.findall('clipitem'):
        name = clip_item.findtext('name', 'Unnamed')

        # Get timing
        start = int(clip_item.findtext('start', '0'))
        end = int(clip_item.findtext('end', '0'))
        in_point = int(clip_item.findtext('in', '0'))
        out_point = int(clip_item.findtext('out', '0'))

        # Convert frames to seconds
        timeline_in = start / frame_rate
        duration = (end - start) / frame_rate
        source_in = in_point / frame_rate
        source_out = out_point / frame_rate

        # Get source file
        source_path = None
        file_elem = clip_item.find('file')
        if file_elem is not None:
            pathurl = file_elem.findtext('pathurl', '')
            if pathurl:
                # Convert file:// URL to path
                if pathurl.startswith('file://'):
                    source_path = Path(pathurl[7:])

        clips.append(TimelineClip(
            name=name,
            source_path=source_path,
            source_in=source_in,
            source_out=source_out,
            timeline_in=timeline_in,
            duration=duration,
            track_index=0,
            clip_type="video",
            effects=[],
            metadata={}
        ))

    return clips


def _parse_generic_xml(root: ET.Element, filepath: Path) -> Timeline:
    """Try to parse unknown XML format."""
    # Look for common patterns
    clips = []

    # Try to find any clip-like elements
    for elem in root.iter():
        if 'clip' in elem.tag.lower():
            name = elem.get('name') or elem.findtext('name', 'Unnamed')
            clips.append(TimelineClip(
                name=name,
                source_path=None,
                source_in=0,
                source_out=0,
                timeline_in=0,
                duration=0,
                track_index=0,
                clip_type="video",
                effects=[],
                metadata={}
            ))

    return Timeline(
        name=filepath.stem,
        frame_rate=24.0,
        duration=0,
        width=1920,
        height=1080,
        clips=clips,
        source_format="unknown"
    )


def export_fcpxml(
    timeline: Timeline,
    output_path: Path,
    graded_clips: Optional[Dict[str, Path]] = None
) -> None:
    """
    Export timeline to FCPXML format.

    Args:
        timeline: Timeline to export
        output_path: Output file path
        graded_clips: Optional mapping of clip names to graded file paths
    """
    # Create FCPXML structure
    root = ET.Element('fcpxml', version="1.10")

    # Add resources
    resources = ET.SubElement(root, 'resources')

    # Add library/event/project structure
    library = ET.SubElement(root, 'library')
    event = ET.SubElement(library, 'event', name=timeline.name)
    project = ET.SubElement(event, 'project', name=timeline.name)

    # Add sequence
    sequence = ET.SubElement(project, 'sequence')
    spine = ET.SubElement(sequence, 'spine')

    # Add clips
    for clip in timeline.clips:
        clip_elem = ET.SubElement(
            spine, 'asset-clip',
            name=clip.name,
            offset=f"{clip.timeline_in}s",
            duration=f"{clip.duration}s"
        )

    # Write to file
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")

    with open(output_path, 'wb') as f:
        tree.write(f, encoding='utf-8', xml_declaration=True)
