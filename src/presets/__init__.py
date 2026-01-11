"""
RealGrade Pro - Preset System

This package provides color grading presets optimized for real estate:
- Preset management (load, save, apply)
- Built-in presets for different property types
- Custom preset creation
"""

from .preset_manager import (
    PresetSettings,
    Preset,
    PresetManager,
    get_default_presets,
    apply_preset_to_settings,
)

__all__ = [
    'PresetSettings',
    'Preset',
    'PresetManager',
    'get_default_presets',
    'apply_preset_to_settings',
]
