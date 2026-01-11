"""
RealGrade Pro - NLE Integration

This package handles integration with Non-Linear Editors:
- Timeline XML/EDL parsing (FCP X, Premiere, Resolve)
- Timeline reconstruction and clip management
- Export to various NLE formats
"""

from .xml_parser import (
    Timeline,
    TimelineClip,
    parse_timeline_xml,
    export_fcpxml,
)

from .edl_parser import (
    EDL,
    EDLEvent,
    parse_edl,
    export_edl,
    timecode_to_seconds,
    seconds_to_timecode,
    edl_to_timeline_clips,
)

from .timeline_manager import (
    ProcessedClip,
    ManagedTimeline,
    TimelineManager,
)

from .export_manager import (
    ExportCodec,
    ExportProfile,
    ExportSettings,
    ExportManager,
    get_codec_settings,
    get_profile_settings,
    EXPORT_PROFILES,
)

__all__ = [
    # XML Parser
    'Timeline',
    'TimelineClip',
    'parse_timeline_xml',
    'export_fcpxml',
    # EDL Parser
    'EDL',
    'EDLEvent',
    'parse_edl',
    'export_edl',
    'timecode_to_seconds',
    'seconds_to_timecode',
    'edl_to_timeline_clips',
    # Timeline Manager
    'ProcessedClip',
    'ManagedTimeline',
    'TimelineManager',
    # Export Manager
    'ExportCodec',
    'ExportProfile',
    'ExportSettings',
    'ExportManager',
    'get_codec_settings',
    'get_profile_settings',
    'EXPORT_PROFILES',
]
