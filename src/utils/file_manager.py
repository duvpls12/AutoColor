"""
File Manager

Handles file operations, batch processing, and output organization.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Callable, Any
from enum import Enum
import shutil
import os
import re


class FileType(Enum):
    """Supported file types."""
    VIDEO = "video"
    IMAGE = "image"
    LUT = "lut"
    TIMELINE = "timeline"
    PRESET = "preset"
    UNKNOWN = "unknown"


# File extension mappings
VIDEO_EXTENSIONS = {
    '.mp4', '.mov', '.avi', '.mkv', '.mxf', '.r3d',
    '.braw', '.ari', '.dpx', '.exr', '.mts', '.m2ts',
    '.webm', '.wmv', '.flv', '.m4v', '.3gp'
}

IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.tiff', '.tif', '.exr',
    '.dpx', '.raw', '.cr2', '.cr3', '.nef', '.arw',
    '.dng', '.orf', '.rw2', '.pef', '.srw'
}

LUT_EXTENSIONS = {'.cube', '.3dl', '.csp', '.lut', '.mga', '.spi3d'}

TIMELINE_EXTENSIONS = {'.xml', '.fcpxml', '.edl', '.aaf', '.otio'}

PRESET_EXTENSIONS = {'.json', '.preset'}


@dataclass
class FileInfo:
    """Information about a file."""
    path: Path
    file_type: FileType
    size: int
    exists: bool

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def suffix(self) -> str:
        return self.path.suffix.lower()


def get_file_type(filepath: Path) -> FileType:
    """
    Determine the type of a file based on extension.

    Args:
        filepath: Path to file

    Returns:
        FileType enum value
    """
    ext = filepath.suffix.lower()

    if ext in VIDEO_EXTENSIONS:
        return FileType.VIDEO
    elif ext in IMAGE_EXTENSIONS:
        return FileType.IMAGE
    elif ext in LUT_EXTENSIONS:
        return FileType.LUT
    elif ext in TIMELINE_EXTENSIONS:
        return FileType.TIMELINE
    elif ext in PRESET_EXTENSIONS:
        return FileType.PRESET

    return FileType.UNKNOWN


def get_file_info(filepath: Path) -> FileInfo:
    """
    Get information about a file.

    Args:
        filepath: Path to file

    Returns:
        FileInfo object
    """
    filepath = Path(filepath)
    exists = filepath.exists()

    return FileInfo(
        path=filepath,
        file_type=get_file_type(filepath),
        size=filepath.stat().st_size if exists else 0,
        exists=exists
    )


def find_files(
    directory: Path,
    file_type: Optional[FileType] = None,
    recursive: bool = True,
    pattern: Optional[str] = None
) -> List[Path]:
    """
    Find files in a directory.

    Args:
        directory: Directory to search
        file_type: Optional filter by file type
        recursive: Search subdirectories
        pattern: Optional glob pattern

    Returns:
        List of matching file paths
    """
    directory = Path(directory)

    if not directory.exists():
        return []

    # Get extension filter
    extensions = None
    if file_type == FileType.VIDEO:
        extensions = VIDEO_EXTENSIONS
    elif file_type == FileType.IMAGE:
        extensions = IMAGE_EXTENSIONS
    elif file_type == FileType.LUT:
        extensions = LUT_EXTENSIONS
    elif file_type == FileType.TIMELINE:
        extensions = TIMELINE_EXTENSIONS
    elif file_type == FileType.PRESET:
        extensions = PRESET_EXTENSIONS

    # Find files
    if pattern:
        if recursive:
            files = list(directory.rglob(pattern))
        else:
            files = list(directory.glob(pattern))
    else:
        if recursive:
            files = [f for f in directory.rglob('*') if f.is_file()]
        else:
            files = [f for f in directory.iterdir() if f.is_file()]

    # Filter by extension if specified
    if extensions:
        files = [f for f in files if f.suffix.lower() in extensions]

    return sorted(files)


def generate_output_path(
    input_path: Path,
    output_dir: Optional[Path] = None,
    suffix: str = "_graded",
    extension: Optional[str] = None,
    preserve_structure: bool = False,
    base_dir: Optional[Path] = None
) -> Path:
    """
    Generate an output path for a processed file.

    Args:
        input_path: Original input file path
        output_dir: Output directory
        suffix: Suffix to add before extension
        extension: Override output extension
        preserve_structure: Keep subdirectory structure
        base_dir: Base directory for structure preservation

    Returns:
        Generated output path
    """
    input_path = Path(input_path)

    # Determine output directory
    if output_dir is None:
        output_dir = input_path.parent / "output"
    else:
        output_dir = Path(output_dir)

    # Preserve directory structure if requested
    if preserve_structure and base_dir:
        try:
            rel_path = input_path.parent.relative_to(base_dir)
            output_dir = output_dir / rel_path
        except ValueError:
            pass

    # Generate filename
    stem = input_path.stem
    ext = extension if extension else input_path.suffix

    # Ensure extension starts with dot
    if ext and not ext.startswith('.'):
        ext = '.' + ext

    output_name = f"{stem}{suffix}{ext}"
    output_path = output_dir / output_name

    return output_path


def ensure_unique_path(filepath: Path) -> Path:
    """
    Ensure a path is unique by adding a number suffix if needed.

    Args:
        filepath: Desired path

    Returns:
        Unique path (may be same as input)
    """
    if not filepath.exists():
        return filepath

    stem = filepath.stem
    suffix = filepath.suffix
    parent = filepath.parent

    counter = 1
    while True:
        new_path = parent / f"{stem}_{counter}{suffix}"
        if not new_path.exists():
            return new_path
        counter += 1


def create_output_directory(
    output_dir: Path,
    subdirs: Optional[List[str]] = None
) -> Path:
    """
    Create output directory structure.

    Args:
        output_dir: Base output directory
        subdirs: Optional list of subdirectories to create

    Returns:
        Path to output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if subdirs:
        for subdir in subdirs:
            (output_dir / subdir).mkdir(exist_ok=True)

    return output_dir


def copy_file(src: Path, dst: Path, overwrite: bool = False) -> Path:
    """
    Copy a file.

    Args:
        src: Source path
        dst: Destination path
        overwrite: Allow overwriting existing files

    Returns:
        Destination path
    """
    src = Path(src)
    dst = Path(dst)

    if not overwrite and dst.exists():
        dst = ensure_unique_path(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

    return dst


def move_file(src: Path, dst: Path, overwrite: bool = False) -> Path:
    """
    Move a file.

    Args:
        src: Source path
        dst: Destination path
        overwrite: Allow overwriting existing files

    Returns:
        Destination path
    """
    src = Path(src)
    dst = Path(dst)

    if not overwrite and dst.exists():
        dst = ensure_unique_path(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))

    return dst


def delete_file(filepath: Path, safe: bool = True) -> bool:
    """
    Delete a file.

    Args:
        filepath: Path to file
        safe: If True, move to trash instead of permanent delete

    Returns:
        True if successful
    """
    filepath = Path(filepath)

    if not filepath.exists():
        return False

    try:
        if safe:
            # Try to use trash if available
            try:
                import send2trash
                send2trash.send2trash(str(filepath))
            except ImportError:
                filepath.unlink()
        else:
            filepath.unlink()
        return True
    except Exception as e:
        print(f"Warning: Could not delete file: {e}")
        return False


def sanitize_filename(name: str, max_length: int = 255) -> str:
    """
    Sanitize a string for use as a filename.

    Args:
        name: Original name
        max_length: Maximum length

    Returns:
        Sanitized filename
    """
    # Remove or replace invalid characters
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        name = name.replace(char, '_')

    # Remove control characters
    name = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', name)

    # Collapse multiple underscores/spaces
    name = re.sub(r'[_\s]+', '_', name)

    # Strip leading/trailing whitespace and dots
    name = name.strip(' .')

    # Truncate if too long
    if len(name) > max_length:
        name = name[:max_length]

    return name or "unnamed"


class BatchProcessor:
    """
    Handles batch file processing operations.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        preserve_structure: bool = False
    ):
        """
        Initialize batch processor.

        Args:
            output_dir: Output directory
            preserve_structure: Preserve input directory structure
        """
        self.output_dir = Path(output_dir) if output_dir else None
        self.preserve_structure = preserve_structure
        self.processed: List[Path] = []
        self.failed: List[tuple] = []  # (path, error)

    def process_files(
        self,
        files: List[Path],
        process_func: Callable[[Path, Path], None],
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Process a batch of files.

        Args:
            files: List of input files
            process_func: Function to process each file (input, output) -> None
            progress_callback: Optional progress callback (current, total, status)

        Returns:
            Results dictionary
        """
        total = len(files)
        self.processed = []
        self.failed = []

        for i, input_path in enumerate(files):
            if progress_callback:
                progress_callback(i, total, f"Processing {input_path.name}")

            try:
                # Generate output path
                output_path = generate_output_path(
                    input_path,
                    self.output_dir,
                    preserve_structure=self.preserve_structure,
                    base_dir=input_path.parent.parent if self.preserve_structure else None
                )

                # Ensure output directory exists
                output_path.parent.mkdir(parents=True, exist_ok=True)

                # Process file
                process_func(input_path, output_path)
                self.processed.append(output_path)

            except Exception as e:
                self.failed.append((input_path, str(e)))

        if progress_callback:
            progress_callback(total, total, "Complete")

        return {
            "total": total,
            "processed": len(self.processed),
            "failed": len(self.failed),
            "processed_files": self.processed,
            "failed_files": self.failed
        }
