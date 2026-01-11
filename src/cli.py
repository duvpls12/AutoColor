"""
RealGrade Pro - Command Line Interface

Provides CLI access to color grading functionality.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .main import RealGradePro
from .utils import find_files, FileType, format_duration, format_file_size


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="realgrade",
        description="RealGrade Pro - Automatic color grading for real estate video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  realgrade process video.mp4
  realgrade process video.mp4 -o graded_video.mp4
  realgrade process video.mp4 --preset "Luxury Modern"
  realgrade batch ./videos/ -o ./output/
  realgrade presets
  realgrade info video.mp4
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Process command
    process_parser = subparsers.add_parser(
        "process",
        help="Process a single video file"
    )
    process_parser.add_argument(
        "input",
        type=Path,
        help="Input video file"
    )
    process_parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Output file path"
    )
    process_parser.add_argument(
        "-p", "--preset",
        type=str,
        default=None,
        help="Preset name to apply"
    )
    process_parser.add_argument(
        "--lut",
        action="store_true",
        help="Generate LUT file alongside output"
    )
    process_parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress output"
    )

    # Batch command
    batch_parser = subparsers.add_parser(
        "batch",
        help="Process multiple video files"
    )
    batch_parser.add_argument(
        "input",
        type=Path,
        help="Input directory or file pattern"
    )
    batch_parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Output directory"
    )
    batch_parser.add_argument(
        "-p", "--preset",
        type=str,
        default=None,
        help="Preset name to apply"
    )
    batch_parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Search subdirectories"
    )
    batch_parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress output"
    )

    # Presets command
    presets_parser = subparsers.add_parser(
        "presets",
        help="List available presets"
    )
    presets_parser.add_argument(
        "-c", "--category",
        type=str,
        help="Filter by category"
    )
    presets_parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed preset info"
    )

    # Info command
    info_parser = subparsers.add_parser(
        "info",
        help="Display video file information"
    )
    info_parser.add_argument(
        "input",
        type=Path,
        help="Video file to analyze"
    )
    info_parser.add_argument(
        "--detect-log",
        action="store_true",
        help="Detect LOG format"
    )

    # Version
    parser.add_argument(
        "-v", "--version",
        action="version",
        version="RealGrade Pro 1.0.0"
    )

    return parser


def cmd_process(args: argparse.Namespace) -> int:
    """Handle the process command."""
    app = RealGradePro()

    input_path = args.input
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return 1

    print(f"Processing: {input_path.name}")

    def progress_callback(percent, message):
        if not args.quiet:
            bar_width = 40
            filled = int(bar_width * percent / 100)
            bar = "=" * filled + "-" * (bar_width - filled)
            print(f"\r[{bar}] {percent:.1f}% {message}", end="", flush=True)

    try:
        output_path = app.process_video(
            input_path,
            output_path=args.output,
            preset_name=args.preset,
            generate_lut_file=args.lut,
            progress_callback=progress_callback
        )

        if not args.quiet:
            print()  # New line after progress bar

        print(f"Output: {output_path}")

        if args.lut:
            lut_path = output_path.with_suffix('.cube')
            if lut_path.exists():
                print(f"LUT: {lut_path}")

        return 0

    except Exception as e:
        print(f"\nError: {e}")
        return 1


def cmd_batch(args: argparse.Namespace) -> int:
    """Handle the batch command."""
    app = RealGradePro()

    input_path = args.input

    # Find input files
    if input_path.is_file():
        input_files = [input_path]
    elif input_path.is_dir():
        input_files = find_files(
            input_path,
            file_type=FileType.VIDEO,
            recursive=args.recursive
        )
    else:
        print(f"Error: Invalid input path: {input_path}")
        return 1

    if not input_files:
        print("No video files found.")
        return 1

    print(f"Found {len(input_files)} video file(s)")

    def progress_callback(current, total, filename):
        if not args.quiet:
            print(f"[{current + 1}/{total}] Processing: {filename}")

    try:
        output_paths = app.process_batch(
            input_files,
            output_dir=args.output,
            preset_name=args.preset,
            progress_callback=progress_callback
        )

        print(f"\nCompleted: {len(output_paths)} file(s) processed")
        return 0

    except Exception as e:
        print(f"\nError: {e}")
        return 1


def cmd_presets(args: argparse.Namespace) -> int:
    """Handle the presets command."""
    app = RealGradePro()

    presets = app.list_presets()

    if args.category:
        presets = [p for p in presets if p.category == args.category]

    if not presets:
        print("No presets found.")
        return 0

    print("Available Presets:")
    print("-" * 60)

    for preset in presets:
        if args.verbose:
            print(f"\n{preset.name}")
            print(f"  Category:    {preset.category}")
            print(f"  Description: {preset.description}")
            print(f"  Contrast:    {preset.settings.contrast}")
            print(f"  Saturation:  {preset.settings.saturation}")
            print(f"  Warmth:      {preset.settings.warmth}")
        else:
            print(f"  {preset.name:25} [{preset.category}] - {preset.description}")

    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """Handle the info command."""
    from .utils import extract_metadata

    input_path = args.input
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        return 1

    try:
        metadata = extract_metadata(input_path)

        print(f"File: {metadata.filename}")
        print("-" * 60)
        print(f"Size:        {format_file_size(metadata.file_size)}")
        print(f"Resolution:  {metadata.width}x{metadata.height}")
        print(f"Frame Rate:  {metadata.frame_rate:.2f} fps")
        print(f"Duration:    {format_duration(metadata.duration)}")
        print(f"Codec:       {metadata.codec}")
        print(f"Pixel Fmt:   {metadata.pixel_format}")

        if metadata.color_space:
            print(f"Color Space: {metadata.color_space}")
        if metadata.color_transfer:
            print(f"Transfer:    {metadata.color_transfer}")

        if metadata.audio_codec:
            print(f"Audio:       {metadata.audio_codec} ({metadata.audio_channels}ch, {metadata.audio_sample_rate}Hz)")

        if metadata.camera_model:
            print(f"Camera:      {metadata.camera_make} {metadata.camera_model}")

        if args.detect_log:
            from .core import detect_log_format, VideoProcessor

            print("-" * 60)
            print("LOG Detection:")

            processor = VideoProcessor(input_path)
            frame = processor.extract_frame(0)

            if frame is not None:
                log_format, confidence = detect_log_format(
                    frame,
                    filename=input_path.name,
                    metadata={"codec": metadata.codec}
                )
                print(f"  Format:     {log_format.value}")
                print(f"  Confidence: {confidence:.1%}")
            else:
                print("  Could not extract frame for analysis")

        return 0

    except Exception as e:
        print(f"Error: {e}")
        return 1


def run_cli(args: Optional[List[str]] = None) -> int:
    """
    Run the CLI with the given arguments.

    Args:
        args: Command line arguments (default: sys.argv[1:])

    Returns:
        Exit code
    """
    parser = create_parser()
    parsed_args = parser.parse_args(args)

    if parsed_args.command is None:
        parser.print_help()
        return 0

    # Dispatch to command handler
    if parsed_args.command == "process":
        return cmd_process(parsed_args)
    elif parsed_args.command == "batch":
        return cmd_batch(parsed_args)
    elif parsed_args.command == "presets":
        return cmd_presets(parsed_args)
    elif parsed_args.command == "info":
        return cmd_info(parsed_args)
    else:
        parser.print_help()
        return 1


def main():
    """Main entry point."""
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
