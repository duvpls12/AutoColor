"""
RealGrade Pro - Color Correction Algorithms

This package contains the core color correction algorithms:
- White balance detection and correction
- Exposure analysis and correction
- Color cast detection and removal
- Window detection and correction
- Skin tone detection and protection
- Mixed lighting analysis
- Shot matching across clips
- Room type detection
"""

from .white_balance import (
    WhiteBalanceCorrection,
    WhiteBalanceZone,
    detect_brightest_neutral,
    gray_world_correction,
    pick_white_balance,
    multi_zone_white_balance,
    blend_zone_corrections,
    apply_white_balance,
    convert_kelvin_to_multipliers,
    create_temperature_correction,
)

from .exposure import (
    ExposureCorrection,
    ExposureAnalysis,
    analyze_exposure,
    calculate_exposure_correction,
    calculate_auto_exposure,
    apply_exposure_correction,
    match_exposure,
    apply_stops_adjustment,
    auto_levels,
)

from .color_cast import (
    ColorCastInfo,
    detect_color_cast,
    remove_color_cast,
    detect_color_cast_histogram,
    analyze_neutral_regions,
    correct_green_tint,
    correct_orange_sodium,
)

from .window_detection import (
    WindowRegion,
    detect_windows,
    apply_window_correction,
    detect_window_frames,
    calculate_window_pull,
    create_gradient_mask,
)

from .skin_protection import (
    SkinDetectionResult,
    detect_skin_pixels,
    detect_skin_regions,
    protect_skin_tones,
    adjust_skin_exposure,
    vectorscope_skin_line_distance,
)

from .mixed_lighting import (
    LightingZone,
    MixedLightingAnalysis,
    analyze_mixed_lighting,
    apply_zoned_correction,
    detect_light_sources,
    create_lighting_gradient_map,
)

from .shot_matching import (
    ShotCharacteristics,
    MatchCorrection,
    analyze_shot,
    calculate_match_correction,
    apply_match_correction,
    histogram_matching,
    match_shots_in_sequence,
    calculate_similarity_score,
)

from .room_detection import (
    RoomType,
    RoomDetectionResult,
    ROOM_COLOR_TEMPS,
    detect_room_type,
    get_room_grading_preset,
)

__all__ = [
    # White balance
    'WhiteBalanceCorrection',
    'WhiteBalanceZone',
    'detect_brightest_neutral',
    'gray_world_correction',
    'pick_white_balance',
    'multi_zone_white_balance',
    'blend_zone_corrections',
    'apply_white_balance',
    'convert_kelvin_to_multipliers',
    'create_temperature_correction',
    # Exposure
    'ExposureCorrection',
    'ExposureAnalysis',
    'analyze_exposure',
    'calculate_exposure_correction',
    'calculate_auto_exposure',
    'apply_exposure_correction',
    'match_exposure',
    'apply_stops_adjustment',
    'auto_levels',
    # Color cast
    'ColorCastInfo',
    'detect_color_cast',
    'remove_color_cast',
    'detect_color_cast_histogram',
    'analyze_neutral_regions',
    'correct_green_tint',
    'correct_orange_sodium',
    # Window detection
    'WindowRegion',
    'detect_windows',
    'apply_window_correction',
    'detect_window_frames',
    'calculate_window_pull',
    'create_gradient_mask',
    # Skin protection
    'SkinDetectionResult',
    'detect_skin_pixels',
    'detect_skin_regions',
    'protect_skin_tones',
    'adjust_skin_exposure',
    'vectorscope_skin_line_distance',
    # Mixed lighting
    'LightingZone',
    'MixedLightingAnalysis',
    'analyze_mixed_lighting',
    'apply_zoned_correction',
    'detect_light_sources',
    'create_lighting_gradient_map',
    # Shot matching
    'ShotCharacteristics',
    'MatchCorrection',
    'analyze_shot',
    'calculate_match_correction',
    'apply_match_correction',
    'histogram_matching',
    'match_shots_in_sequence',
    'calculate_similarity_score',
    # Room detection
    'RoomType',
    'RoomDetectionResult',
    'ROOM_COLOR_TEMPS',
    'detect_room_type',
    'get_room_grading_preset',
]
