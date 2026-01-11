"""
RealGrade Pro - Main Entry Point

Automatic color grading for real estate video.
"""

import sys
from pathlib import Path
from typing import Optional, List

from .core import (
    VideoProcessor,
    ColorPipeline,
    detect_log_format,
    generate_lut,
    save_cube_lut,
)
from .presets import PresetManager, Preset
from .utils import (
    ConfigManager,
    AnalyticsManager,
    find_files,
    FileType,
    generate_output_path,
)


class RealGradePro:
    """
    Main application class for RealGrade Pro.

    Provides high-level API for color grading operations.
    """

    def __init__(self, config_dir: Optional[Path] = None):
        """
        Initialize RealGrade Pro.

        Args:
            config_dir: Optional configuration directory
        """
        self.config = ConfigManager(config_dir)
        self.preset_manager = PresetManager()
        self.analytics = AnalyticsManager()

        # Load user presets
        self.preset_manager.load_user_presets()

    def process_video(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        preset_name: Optional[str] = None,
        generate_lut_file: bool = False,
        progress_callback=None
    ) -> Path:
        """
        Process a single video file.

        Args:
            input_path: Path to input video
            output_path: Optional output path
            preset_name: Name of preset to apply
            generate_lut_file: Whether to generate a LUT file
            progress_callback: Optional progress callback (percent, message)

        Returns:
            Path to output file
        """
        input_path = Path(input_path)

        # Generate output path if not specified
        if output_path is None:
            output_path = generate_output_path(input_path)

        # Get preset
        preset = None
        if preset_name:
            preset = self.preset_manager.get_preset(preset_name)
        else:
            default_preset = self.config.get("color", "default_preset")
            if default_preset:
                preset = self.preset_manager.get_preset(default_preset)

        # Start analytics tracking
        metrics = self.analytics.start_file_processing(input_path)

        try:
            # Create processor
            processor = VideoProcessor(input_path)
            metadata = processor.get_metadata()

            # Detect LOG format
            if self.config.get("color", "auto_detect_log", True):
                sample_frame = processor.extract_frame(0)
                if sample_frame is not None:
                    detected_format, confidence = detect_log_format(
                        sample_frame,
                        filename=input_path.name,
                        metadata={"codec": metadata.codec}
                    )
                    metrics.detected_log_format = detected_format.value

            # Create color pipeline
            pipeline = ColorPipeline()

            # Apply preset settings if available
            if preset:
                pipeline.contrast = preset.settings.contrast
                pipeline.saturation = preset.settings.saturation
                pipeline.enable_skin_protection = preset.settings.skin_protection_enabled
                pipeline.enable_window_detection = True

            # Process video
            processor.process_video(
                output_path,
                frame_callback=lambda f: pipeline.process_frame(f),
                progress_callback=lambda p, t, m: progress_callback(p/t*100, m) if progress_callback else None
            )

            # Generate LUT if requested
            if generate_lut_file:
                lut_path = output_path.with_suffix('.cube')
                self._generate_lut_for_video(input_path, lut_path, pipeline)

            # Complete analytics
            self.analytics.complete_file_processing(metrics, output_path)
            metrics.corrections_applied = ["color_grading"]

            return output_path

        except Exception as e:
            self.analytics.fail_file_processing(metrics, str(e))
            raise

    def process_batch(
        self,
        input_paths: List[Path],
        output_dir: Optional[Path] = None,
        preset_name: Optional[str] = None,
        progress_callback=None
    ) -> List[Path]:
        """
        Process multiple video files.

        Args:
            input_paths: List of input video paths
            output_dir: Output directory
            preset_name: Preset to apply
            progress_callback: Progress callback (current, total, filename)

        Returns:
            List of output paths
        """
        # Start session
        self.analytics.start_session()

        output_paths = []
        total = len(input_paths)

        for i, input_path in enumerate(input_paths):
            if progress_callback:
                progress_callback(i, total, input_path.name)

            try:
                output_path = None
                if output_dir:
                    output_path = output_dir / f"{input_path.stem}_graded{input_path.suffix}"

                result = self.process_video(
                    input_path,
                    output_path,
                    preset_name
                )
                output_paths.append(result)

            except Exception as e:
                print(f"Error processing {input_path}: {e}")

        # End session
        session = self.analytics.end_session()
        if session:
            print(self.analytics.generate_report(session))

        return output_paths

    def _generate_lut_for_video(
        self,
        input_path: Path,
        lut_path: Path,
        pipeline: ColorPipeline
    ) -> None:
        """Generate a LUT file based on the processing applied."""
        lut = generate_lut(
            lambda rgb: pipeline._apply_corrections(rgb),
            size=33
        )
        save_cube_lut(lut, lut_path, title=f"RealGrade - {input_path.stem}")

    def list_presets(self) -> List[Preset]:
        """Get list of available presets."""
        return self.preset_manager.list_presets()

    def get_preset(self, name: str) -> Optional[Preset]:
        """Get a preset by name."""
        return self.preset_manager.get_preset(name)


def main():
    """Main entry point."""
    from .cli import run_cli
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
