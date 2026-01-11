"""
RealGrade Pro - Core Processing Modules

This package contains the core color processing functionality:
- Video I/O and frame extraction
- LOG format detection and conversion
- Color pipeline orchestration
- LUT generation and application
- GPU acceleration
"""

from .log_detection import (
    LogFormat,
    ColorGamut,
    LogProfile,
    detect_log_format,
    analyze_histogram_for_log,
    get_log_format_name,
    get_gamut_name,
)

from .log_transforms import (
    # LOG decode functions
    slog3_to_linear,
    slog2_to_linear,
    vlog_to_linear,
    clog_to_linear,
    clog2_to_linear,
    clog3_to_linear,
    log3g10_to_linear,
    logc3_to_linear,
    logc4_to_linear,
    dlog_to_linear,
    dlog_m_to_linear,
    bmd_film_gen5_to_linear,
    nlog_to_linear,
    flog_to_linear,
    flog2_to_linear,
    protune_flat_to_linear,
    hlg_to_linear,
    pq_to_linear,
    # Output gamma
    linear_to_rec709,
    linear_to_srgb,
    # Matrix operations
    apply_matrix,
    # Convenience functions
    get_transform_functions,
    get_encode_function,
)

from .video_processor import (
    VideoMetadata,
    ProcessingProgress,
    VideoProcessor,
    BatchProcessor,
)

from .color_pipeline import (
    ProcessingMode,
    PipelineSettings,
    PipelineResult,
    ColorPipeline,
    ExposureCorrection,
    WhiteBalanceCorrection,
)

from .lut_engine import (
    LUT3D,
    LUT1D,
    generate_identity_lut,
    generate_lut_from_transform,
    generate_lut_from_pipeline,
    save_cube_lut,
    load_cube_lut,
    apply_lut_trilinear,
    apply_lut_tetrahedral,
    combine_luts,
    resize_lut,
)

from .color_spaces import (
    rgb_to_hsv,
    hsv_to_rgb,
    rgb_to_hsl,
    hsl_to_rgb,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
    get_luminance,
    rgb_to_xyz,
    xyz_to_rgb,
    rgb_to_lab,
    lab_to_rgb,
    kelvin_to_rgb,
    rgb_to_kelvin_approx,
)

from .gpu_accelerator import (
    GPUAccelerator,
    get_accelerator,
    gpu_enabled,
    apply_matrix_gpu,
    apply_lut_gpu,
    apply_gain_gpu,
    apply_lift_gain_gamma_gpu,
    apply_saturation_gpu,
)

__all__ = [
    # Log detection
    'LogFormat',
    'ColorGamut',
    'LogProfile',
    'detect_log_format',
    'analyze_histogram_for_log',
    'get_log_format_name',
    'get_gamut_name',
    # Log transforms
    'slog3_to_linear',
    'slog2_to_linear',
    'vlog_to_linear',
    'clog_to_linear',
    'clog2_to_linear',
    'clog3_to_linear',
    'log3g10_to_linear',
    'logc3_to_linear',
    'logc4_to_linear',
    'dlog_to_linear',
    'dlog_m_to_linear',
    'bmd_film_gen5_to_linear',
    'nlog_to_linear',
    'flog_to_linear',
    'flog2_to_linear',
    'protune_flat_to_linear',
    'hlg_to_linear',
    'pq_to_linear',
    'linear_to_rec709',
    'linear_to_srgb',
    'apply_matrix',
    'get_transform_functions',
    'get_encode_function',
    # Video processor
    'VideoMetadata',
    'ProcessingProgress',
    'VideoProcessor',
    'BatchProcessor',
    # Color pipeline
    'ProcessingMode',
    'PipelineSettings',
    'PipelineResult',
    'ColorPipeline',
    'ExposureCorrection',
    'WhiteBalanceCorrection',
    # LUT engine
    'LUT3D',
    'LUT1D',
    'generate_identity_lut',
    'generate_lut_from_transform',
    'generate_lut_from_pipeline',
    'save_cube_lut',
    'load_cube_lut',
    'apply_lut_trilinear',
    'apply_lut_tetrahedral',
    'combine_luts',
    'resize_lut',
    # Color spaces
    'rgb_to_hsv',
    'hsv_to_rgb',
    'rgb_to_hsl',
    'hsl_to_rgb',
    'rgb_to_ycbcr',
    'ycbcr_to_rgb',
    'get_luminance',
    'rgb_to_xyz',
    'xyz_to_rgb',
    'rgb_to_lab',
    'lab_to_rgb',
    'kelvin_to_rgb',
    'rgb_to_kelvin_approx',
    # GPU
    'GPUAccelerator',
    'get_accelerator',
    'gpu_enabled',
    'apply_matrix_gpu',
    'apply_lut_gpu',
    'apply_gain_gpu',
    'apply_lift_gain_gamma_gpu',
    'apply_saturation_gpu',
]
