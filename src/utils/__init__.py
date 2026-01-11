"""
RealGrade Pro - Utilities

This package provides utility functions and classes:
- Configuration management
- Metadata extraction
- File management
- Analytics and reporting
"""

from .config import (
    ProcessingConfig,
    ColorConfig,
    UIConfig,
    PathConfig,
    AppConfig,
    ConfigManager,
    get_config,
    get_setting,
    set_setting,
)

from .metadata import (
    VideoMetadata,
    extract_metadata,
    save_metadata_sidecar,
    load_metadata_sidecar,
    format_duration,
    format_file_size,
    format_resolution,
)

from .file_manager import (
    FileType,
    FileInfo,
    get_file_type,
    get_file_info,
    find_files,
    generate_output_path,
    ensure_unique_path,
    create_output_directory,
    copy_file,
    move_file,
    delete_file,
    sanitize_filename,
    BatchProcessor,
)

from .analytics import (
    JobStatus,
    ProcessingMetrics,
    SessionStats,
    AnalyticsManager,
)

__all__ = [
    # Config
    'ProcessingConfig',
    'ColorConfig',
    'UIConfig',
    'PathConfig',
    'AppConfig',
    'ConfigManager',
    'get_config',
    'get_setting',
    'set_setting',
    # Metadata
    'VideoMetadata',
    'extract_metadata',
    'save_metadata_sidecar',
    'load_metadata_sidecar',
    'format_duration',
    'format_file_size',
    'format_resolution',
    # File Manager
    'FileType',
    'FileInfo',
    'get_file_type',
    'get_file_info',
    'find_files',
    'generate_output_path',
    'ensure_unique_path',
    'create_output_directory',
    'copy_file',
    'move_file',
    'delete_file',
    'sanitize_filename',
    'BatchProcessor',
    # Analytics
    'JobStatus',
    'ProcessingMetrics',
    'SessionStats',
    'AnalyticsManager',
]
