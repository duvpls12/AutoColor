"""
RealGrade Pro - Video Scope Visualizations

This package provides professional video scopes for color analysis:
- Waveform monitor (luminance distribution)
- Vectorscope (color distribution)
- RGB Parade (per-channel waveforms)
- Histogram (tonal distribution)
"""

from .waveform import (
    generate_waveform,
    generate_waveform_fast,
    analyze_waveform,
)

from .vectorscope import (
    generate_vectorscope,
    generate_vectorscope_fast,
    analyze_vectorscope,
    check_skin_on_line,
)

from .rgb_parade import (
    generate_rgb_parade,
    analyze_rgb_parade,
    detect_channel_clipping,
)

from .histogram import (
    generate_histogram,
    analyze_histogram,
    detect_exposure_issues,
)

__all__ = [
    # Waveform
    'generate_waveform',
    'generate_waveform_fast',
    'analyze_waveform',
    # Vectorscope
    'generate_vectorscope',
    'generate_vectorscope_fast',
    'analyze_vectorscope',
    'check_skin_on_line',
    # RGB Parade
    'generate_rgb_parade',
    'analyze_rgb_parade',
    'detect_channel_clipping',
    # Histogram
    'generate_histogram',
    'analyze_histogram',
    'detect_exposure_issues',
]
