"""
Configuration Management

Handles application configuration loading, saving, and defaults.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Optional, Any, List
import json
import os


@dataclass
class ProcessingConfig:
    """Video processing configuration."""
    default_output_format: str = "prores"
    default_output_codec: str = "prores_422"
    enable_gpu_acceleration: bool = True
    max_concurrent_jobs: int = 4
    preserve_metadata: bool = True
    overwrite_existing: bool = False


@dataclass
class ColorConfig:
    """Color grading configuration."""
    default_preset: str = "Luxury Modern"
    auto_detect_log: bool = True
    default_output_color_space: str = "rec709"
    generate_luts: bool = False
    lut_size: int = 33


@dataclass
class UIConfig:
    """User interface configuration."""
    theme: str = "dark"
    show_scopes: bool = True
    scope_size: int = 256
    auto_preview: bool = True
    remember_window_size: bool = True
    window_width: int = 1400
    window_height: int = 900


@dataclass
class PathConfig:
    """Path configuration."""
    default_output_directory: Optional[str] = None
    lut_directory: Optional[str] = None
    preset_directory: Optional[str] = None
    temp_directory: Optional[str] = None
    recent_files: List[str] = field(default_factory=list)
    max_recent_files: int = 10


@dataclass
class AppConfig:
    """Complete application configuration."""
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "processing": asdict(self.processing),
            "color": asdict(self.color),
            "ui": asdict(self.ui),
            "paths": asdict(self.paths)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AppConfig':
        """Create config from dictionary."""
        return cls(
            processing=ProcessingConfig(**data.get("processing", {})),
            color=ColorConfig(**data.get("color", {})),
            ui=UIConfig(**data.get("ui", {})),
            paths=PathConfig(**data.get("paths", {}))
        )


class ConfigManager:
    """
    Manages application configuration.

    Handles loading, saving, and accessing configuration values.
    """

    DEFAULT_CONFIG_DIR = Path.home() / ".realgrade"
    DEFAULT_CONFIG_FILE = "config.json"

    def __init__(self, config_dir: Optional[Path] = None):
        """
        Initialize config manager.

        Args:
            config_dir: Directory for config files
        """
        self.config_dir = Path(config_dir) if config_dir else self.DEFAULT_CONFIG_DIR
        self.config_file = self.config_dir / self.DEFAULT_CONFIG_FILE
        self.config = AppConfig()

        # Ensure config directory exists
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Load existing config if present
        if self.config_file.exists():
            self.load()

    def load(self) -> None:
        """Load configuration from file."""
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.config = AppConfig.from_dict(data)
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load config: {e}")
            self.config = AppConfig()

    def save(self) -> None:
        """Save configuration to file."""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config.to_dict(), f, indent=2)
        except IOError as e:
            print(f"Warning: Could not save config: {e}")

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """
        Get a configuration value.

        Args:
            section: Config section (processing, color, ui, paths)
            key: Key within section
            default: Default value if not found

        Returns:
            Configuration value
        """
        section_obj = getattr(self.config, section, None)
        if section_obj:
            return getattr(section_obj, key, default)
        return default

    def set(self, section: str, key: str, value: Any) -> None:
        """
        Set a configuration value.

        Args:
            section: Config section
            key: Key within section
            value: Value to set
        """
        section_obj = getattr(self.config, section, None)
        if section_obj and hasattr(section_obj, key):
            setattr(section_obj, key, value)

    def add_recent_file(self, filepath: str) -> None:
        """Add a file to the recent files list."""
        recent = self.config.paths.recent_files

        # Remove if already in list
        if filepath in recent:
            recent.remove(filepath)

        # Add to front
        recent.insert(0, filepath)

        # Trim to max size
        max_files = self.config.paths.max_recent_files
        self.config.paths.recent_files = recent[:max_files]

    def get_recent_files(self) -> List[str]:
        """Get list of recent files."""
        return self.config.paths.recent_files

    def reset_to_defaults(self) -> None:
        """Reset configuration to defaults."""
        self.config = AppConfig()
        self.save()


# Global config instance
_config_manager: Optional[ConfigManager] = None


def get_config() -> ConfigManager:
    """Get the global config manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def get_setting(section: str, key: str, default: Any = None) -> Any:
    """Convenience function to get a setting."""
    return get_config().get(section, key, default)


def set_setting(section: str, key: str, value: Any) -> None:
    """Convenience function to set a setting."""
    config = get_config()
    config.set(section, key, value)
    config.save()
