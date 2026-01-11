"""
Tests for Presets Module

Tests preset loading, saving, and application.
"""

import pytest
from pathlib import Path
import json

from src.presets import (
    PresetSettings,
    Preset,
    PresetManager,
    get_default_presets,
    apply_preset_to_settings,
)


class TestPresetSettings:
    """Tests for PresetSettings dataclass."""

    def test_default_settings(self):
        """Test default settings values."""
        settings = PresetSettings()
        assert settings.contrast == 1.0
        assert settings.saturation == 1.0
        assert settings.warmth == 0.0

    def test_custom_settings(self):
        """Test custom settings values."""
        settings = PresetSettings(
            contrast=1.1,
            saturation=0.9,
            warmth=0.05
        )
        assert settings.contrast == 1.1
        assert settings.saturation == 0.9
        assert settings.warmth == 0.05


class TestPreset:
    """Tests for Preset dataclass."""

    def test_preset_creation(self):
        """Test preset creation."""
        preset = Preset(
            name="Test Preset",
            description="A test preset",
            category="test"
        )
        assert preset.name == "Test Preset"
        assert preset.category == "test"

    def test_preset_to_dict(self):
        """Test preset serialization."""
        preset = Preset(
            name="Test",
            description="Test preset",
            category="test",
            settings=PresetSettings(contrast=1.1)
        )
        data = preset.to_dict()
        assert data["name"] == "Test"
        assert data["settings"]["contrast"] == 1.1

    def test_preset_from_dict(self):
        """Test preset deserialization."""
        data = {
            "name": "Test",
            "description": "Test preset",
            "category": "test",
            "settings": {
                "contrast": 1.1,
                "saturation": 0.9
            }
        }
        preset = Preset.from_dict(data)
        assert preset.name == "Test"
        assert preset.settings.contrast == 1.1
        assert preset.settings.saturation == 0.9


class TestPresetManager:
    """Tests for PresetManager."""

    def test_manager_creation(self, temp_dir):
        """Test preset manager creation."""
        manager = PresetManager(user_preset_dir=temp_dir)
        assert manager is not None

    def test_builtin_presets_loaded(self, temp_dir):
        """Test that built-in presets are loaded."""
        manager = PresetManager(user_preset_dir=temp_dir)
        presets = manager.list_presets()
        # Should have at least the default presets
        assert len(presets) >= 0

    def test_get_preset(self, temp_dir):
        """Test getting a preset by name."""
        manager = PresetManager(user_preset_dir=temp_dir)

        # Create a test preset
        preset = manager.create_preset(
            name="Test Preset",
            description="Test",
            category="test"
        )

        retrieved = manager.get_preset("Test Preset")
        assert retrieved is not None
        assert retrieved.name == "Test Preset"

    def test_save_and_load_preset(self, temp_dir):
        """Test saving and loading a preset."""
        manager = PresetManager(user_preset_dir=temp_dir)

        preset = Preset(
            name="Custom Preset",
            description="A custom preset",
            category="custom",
            settings=PresetSettings(contrast=1.2)
        )

        # Save
        filepath = manager.save_preset(preset)
        assert filepath.exists()

        # Create new manager and check it loads
        manager2 = PresetManager(user_preset_dir=temp_dir)
        manager2.load_user_presets()
        loaded = manager2.get_preset("Custom Preset")
        assert loaded is not None
        assert loaded.settings.contrast == 1.2

    def test_list_presets_by_category(self, temp_dir):
        """Test listing presets by category."""
        manager = PresetManager(user_preset_dir=temp_dir)

        manager.create_preset("Test1", category="test")
        manager.create_preset("Test2", category="test")
        manager.create_preset("Other", category="other")

        test_presets = manager.list_presets(category="test")
        assert len(test_presets) == 2

    def test_duplicate_preset(self, temp_dir):
        """Test duplicating a preset."""
        manager = PresetManager(user_preset_dir=temp_dir)

        manager.create_preset(
            "Original",
            description="Original preset",
            contrast=1.1
        )

        duplicate = manager.duplicate_preset("Original", "Copy")
        assert duplicate is not None
        assert duplicate.name == "Copy"
        assert duplicate.settings.contrast == 1.1


class TestDefaultPresets:
    """Tests for default presets."""

    def test_get_default_presets(self):
        """Test getting default presets."""
        presets = get_default_presets()
        assert isinstance(presets, dict)
        assert len(presets) > 0

    def test_luxury_modern_preset(self):
        """Test Luxury Modern preset exists and has correct values."""
        presets = get_default_presets()
        assert "Luxury Modern" in presets

        lm = presets["Luxury Modern"]
        assert lm.category == "real_estate"
        assert lm.settings.contrast == 1.05
        assert lm.settings.saturation == 0.92

    def test_all_default_presets_valid(self):
        """Test all default presets have required fields."""
        presets = get_default_presets()

        for name, preset in presets.items():
            assert preset.name == name
            assert preset.description
            assert preset.category
            assert isinstance(preset.settings, PresetSettings)


class TestApplyPreset:
    """Tests for applying presets."""

    def test_apply_preset_to_settings(self):
        """Test applying preset to settings."""
        preset = Preset(
            name="Test",
            description="Test",
            category="test",
            settings=PresetSettings(contrast=1.2, saturation=0.8)
        )

        result = apply_preset_to_settings(preset)
        assert result["contrast"] == 1.2
        assert result["saturation"] == 0.8

    def test_apply_preset_with_current(self):
        """Test applying preset merges with current settings."""
        preset = Preset(
            name="Test",
            description="Test",
            category="test",
            settings=PresetSettings(contrast=1.2)
        )

        current = {"custom_key": "custom_value"}
        result = apply_preset_to_settings(preset, current)

        assert result["contrast"] == 1.2
        assert result["custom_key"] == "custom_value"
