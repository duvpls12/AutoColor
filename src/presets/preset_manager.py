"""
Preset Manager

Handles loading, saving, and applying color grading presets.
Includes built-in presets for real estate photography.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any
import json


@dataclass
class PresetSettings:
    """Color grading preset settings."""
    # Exposure/contrast
    contrast: float = 1.0
    brightness: float = 0.0
    exposure_compensation: float = 0.0

    # Saturation
    saturation: float = 1.0
    vibrance: float = 1.0

    # White balance
    warmth: float = 0.0  # -1 to 1, negative = cooler
    tint: float = 0.0    # -1 to 1, green to magenta

    # Target levels (IRE)
    target_black_ire: float = 5.0
    target_white_ire: float = 92.0
    target_mid_ire: float = 50.0

    # Window handling
    window_pull_strength: float = 0.7
    window_feather: float = 0.3
    highlight_recovery: float = 0.5

    # Skin protection
    skin_protection_enabled: bool = True
    skin_protection_strength: float = 0.8

    # Mixed lighting
    mixed_lighting_correction: bool = True
    mixed_lighting_strength: float = 0.6

    # Shadows/highlights
    shadow_lift: float = 0.0
    highlight_rolloff: float = 0.0

    # Color adjustments
    red_gain: float = 1.0
    green_gain: float = 1.0
    blue_gain: float = 1.0

    # Output settings
    output_color_space: str = "rec709"
    apply_gamma_correction: bool = True


@dataclass
class Preset:
    """A complete color grading preset."""
    name: str
    description: str
    category: str  # "real_estate", "commercial", "creative", "custom"
    settings: PresetSettings = field(default_factory=PresetSettings)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert preset to dictionary for serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "settings": asdict(self.settings),
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Preset':
        """Create preset from dictionary."""
        settings_data = data.get("settings", {})
        settings = PresetSettings(**settings_data)

        return cls(
            name=data.get("name", "Unnamed"),
            description=data.get("description", ""),
            category=data.get("category", "custom"),
            settings=settings,
            metadata=data.get("metadata", {})
        )


class PresetManager:
    """
    Manages color grading presets.

    Handles loading built-in presets, user presets,
    and saving custom presets.
    """

    def __init__(self, user_preset_dir: Optional[Path] = None):
        """
        Initialize preset manager.

        Args:
            user_preset_dir: Directory for user presets
        """
        self.presets: Dict[str, Preset] = {}
        self._builtin_dir = Path(__file__).parent / "defaults"
        self._user_dir = user_preset_dir or Path.home() / ".realgrade" / "presets"

        # Load built-in presets
        self._load_builtin_presets()

    def _load_builtin_presets(self) -> None:
        """Load all built-in presets."""
        if self._builtin_dir.exists():
            for preset_file in self._builtin_dir.glob("*.json"):
                try:
                    preset = self.load_preset_file(preset_file)
                    self.presets[preset.name] = preset
                except Exception as e:
                    print(f"Warning: Failed to load preset {preset_file}: {e}")

    def load_user_presets(self) -> None:
        """Load all user presets from the user directory."""
        if self._user_dir.exists():
            for preset_file in self._user_dir.glob("*.json"):
                try:
                    preset = self.load_preset_file(preset_file)
                    self.presets[preset.name] = preset
                except Exception as e:
                    print(f"Warning: Failed to load user preset {preset_file}: {e}")

    def load_preset_file(self, filepath: Path) -> Preset:
        """
        Load a preset from a JSON file.

        Args:
            filepath: Path to preset JSON file

        Returns:
            Loaded Preset object
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return Preset.from_dict(data)

    def save_preset(
        self,
        preset: Preset,
        filepath: Optional[Path] = None
    ) -> Path:
        """
        Save a preset to file.

        Args:
            preset: Preset to save
            filepath: Optional specific path, otherwise saves to user dir

        Returns:
            Path where preset was saved
        """
        if filepath is None:
            # Create user preset directory if needed
            self._user_dir.mkdir(parents=True, exist_ok=True)

            # Generate filename from preset name
            safe_name = "".join(
                c if c.isalnum() or c in "_-" else "_"
                for c in preset.name.lower()
            )
            filepath = self._user_dir / f"{safe_name}.json"

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(preset.to_dict(), f, indent=2)

        # Add to loaded presets
        self.presets[preset.name] = preset

        return filepath

    def get_preset(self, name: str) -> Optional[Preset]:
        """
        Get a preset by name.

        Args:
            name: Preset name

        Returns:
            Preset if found, None otherwise
        """
        return self.presets.get(name)

    def list_presets(self, category: Optional[str] = None) -> List[Preset]:
        """
        List all available presets.

        Args:
            category: Optional filter by category

        Returns:
            List of presets
        """
        presets = list(self.presets.values())

        if category:
            presets = [p for p in presets if p.category == category]

        return sorted(presets, key=lambda p: p.name)

    def delete_preset(self, name: str) -> bool:
        """
        Delete a user preset.

        Args:
            name: Preset name

        Returns:
            True if deleted, False if not found or built-in
        """
        preset = self.presets.get(name)
        if not preset:
            return False

        # Check if it's a user preset
        safe_name = "".join(
            c if c.isalnum() or c in "_-" else "_"
            for c in name.lower()
        )
        user_file = self._user_dir / f"{safe_name}.json"

        if user_file.exists():
            user_file.unlink()
            del self.presets[name]
            return True

        return False

    def create_preset(
        self,
        name: str,
        description: str = "",
        category: str = "custom",
        **settings_kwargs
    ) -> Preset:
        """
        Create a new preset with specified settings.

        Args:
            name: Preset name
            description: Preset description
            category: Preset category
            **settings_kwargs: Settings values

        Returns:
            New Preset object
        """
        settings = PresetSettings(**settings_kwargs)

        preset = Preset(
            name=name,
            description=description,
            category=category,
            settings=settings
        )

        self.presets[name] = preset
        return preset

    def duplicate_preset(
        self,
        source_name: str,
        new_name: str
    ) -> Optional[Preset]:
        """
        Duplicate an existing preset with a new name.

        Args:
            source_name: Name of preset to duplicate
            new_name: Name for the new preset

        Returns:
            New Preset if source found, None otherwise
        """
        source = self.presets.get(source_name)
        if not source:
            return None

        # Deep copy the settings
        new_preset = Preset(
            name=new_name,
            description=f"Copy of {source.description}",
            category="custom",
            settings=PresetSettings(**asdict(source.settings)),
            metadata=dict(source.metadata)
        )

        self.presets[new_name] = new_preset
        return new_preset


def get_default_presets() -> Dict[str, Preset]:
    """
    Get all default built-in presets.

    Returns:
        Dictionary of preset name to Preset
    """
    presets = {}

    # Luxury Modern
    presets["Luxury Modern"] = Preset(
        name="Luxury Modern",
        description="Clean, neutral tones for contemporary properties",
        category="real_estate",
        settings=PresetSettings(
            contrast=1.05,
            saturation=0.92,
            warmth=-0.05,
            target_black_ire=5,
            target_white_ire=92,
            window_pull_strength=0.8,
            highlight_recovery=0.6,
            shadow_lift=0.02
        )
    )

    # Traditional Warm
    presets["Traditional Warm"] = Preset(
        name="Traditional Warm",
        description="Warm, inviting tones for traditional homes",
        category="real_estate",
        settings=PresetSettings(
            contrast=1.08,
            saturation=1.05,
            warmth=0.1,
            target_black_ire=6,
            target_white_ire=90,
            window_pull_strength=0.7,
            highlight_recovery=0.5,
            shadow_lift=0.03
        )
    )

    # Coastal Bright
    presets["Coastal Bright"] = Preset(
        name="Coastal Bright",
        description="Bright, airy feel for coastal and beachfront",
        category="real_estate",
        settings=PresetSettings(
            contrast=1.02,
            saturation=0.95,
            warmth=-0.08,
            brightness=0.05,
            target_black_ire=8,
            target_white_ire=95,
            window_pull_strength=0.6,
            highlight_recovery=0.4,
            shadow_lift=0.05
        )
    )

    # Commercial Neutral
    presets["Commercial Neutral"] = Preset(
        name="Commercial Neutral",
        description="Professional, neutral look for commercial spaces",
        category="real_estate",
        settings=PresetSettings(
            contrast=1.06,
            saturation=0.88,
            warmth=0.0,
            target_black_ire=4,
            target_white_ire=92,
            window_pull_strength=0.75,
            highlight_recovery=0.55,
            shadow_lift=0.01
        )
    )

    # Twilight
    presets["Twilight"] = Preset(
        name="Twilight",
        description="Optimized for twilight and dusk photography",
        category="real_estate",
        settings=PresetSettings(
            contrast=1.12,
            saturation=1.1,
            warmth=0.15,
            vibrance=1.08,
            target_black_ire=3,
            target_white_ire=88,
            window_pull_strength=0.9,
            highlight_recovery=0.7,
            shadow_lift=-0.02
        )
    )

    return presets


def apply_preset_to_settings(
    preset: Preset,
    current_settings: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Apply a preset to current settings, returning merged settings.

    Args:
        preset: Preset to apply
        current_settings: Current settings to merge with (optional)

    Returns:
        Merged settings dictionary
    """
    preset_settings = asdict(preset.settings)

    if current_settings:
        # Merge with current, preset takes priority
        merged = dict(current_settings)
        merged.update(preset_settings)
        return merged

    return preset_settings
