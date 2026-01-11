# RealGrade Pro

Automatic color grading application for real estate video. RealGrade Pro intelligently analyzes footage from various LOG formats and applies professional color corrections optimized for real estate photography and videography.

## Features

- **Automatic LOG Detection**: Supports Sony S-Log3, Panasonic V-Log, Canon C-Log, RED Log3G10, ARRI LogC, DJI D-Log, Blackmagic Film, and more
- **Intelligent Color Correction**: Automatic white balance, exposure compensation, and color cast removal
- **Window Detection**: Automatically detects and corrects bright windows without blowing out highlights
- **Skin Tone Protection**: Preserves natural skin tones during aggressive corrections
- **Mixed Lighting Handling**: Intelligently handles scenes with multiple light sources
- **Real Estate Presets**: Built-in presets optimized for different property types
- **Professional Scopes**: Waveform, vectorscope, RGB parade, and histogram analysis
- **NLE Integration**: Import/export timelines from Final Cut Pro X, Premiere Pro, and DaVinci Resolve
- **LUT Generation**: Generate 3D LUTs for use in other applications
- **Batch Processing**: Process multiple files with consistent grading

## Installation

### Requirements

- Python 3.11 or higher
- FFmpeg (for video processing)

### Install from source

```bash
git clone https://github.com/yourusername/AutoColor.git
cd AutoColor
pip install -e .
```

### Install dependencies only

```bash
pip install -r requirements.txt
```

## Quick Start

### Command Line Interface

```bash
# Process a single video
realgrade process input.mp4

# Process with a specific preset
realgrade process input.mp4 --preset "Luxury Modern"

# Process with custom output path
realgrade process input.mp4 -o output_graded.mp4

# Generate a LUT alongside the video
realgrade process input.mp4 --lut

# Batch process a directory
realgrade batch ./videos/ -o ./output/

# List available presets
realgrade presets

# Get video information
realgrade info input.mp4 --detect-log
```

### Python API

```python
from src import RealGradePro

# Initialize
app = RealGradePro()

# Process a single video
output_path = app.process_video(
    input_path="input.mp4",
    preset_name="Luxury Modern",
    generate_lut_file=True
)

# List available presets
presets = app.list_presets()
for preset in presets:
    print(f"{preset.name}: {preset.description}")
```

## Built-in Presets

| Preset | Description | Use Case |
|--------|-------------|----------|
| Luxury Modern | Clean, neutral tones | Contemporary homes, modern architecture |
| Traditional Warm | Warm, inviting tones | Colonial homes, craftsman style |
| Coastal Bright | Bright, airy feel | Beach houses, waterfront properties |
| Commercial Neutral | Professional, neutral look | Office spaces, retail, industrial |
| Twilight | Optimized for dusk shots | Twilight exteriors, evening scenes |

## Project Structure

```
AutoColor/
├── src/
│   ├── core/           # Core processing modules
│   │   ├── log_detection.py
│   │   ├── log_transforms.py
│   │   ├── video_processor.py
│   │   ├── lut_engine.py
│   │   ├── color_pipeline.py
│   │   └── ...
│   ├── algorithms/     # Color correction algorithms
│   │   ├── white_balance.py
│   │   ├── exposure.py
│   │   ├── window_detection.py
│   │   ├── skin_protection.py
│   │   └── ...
│   ├── scopes/         # Video scope visualizations
│   │   ├── waveform.py
│   │   ├── vectorscope.py
│   │   ├── rgb_parade.py
│   │   └── histogram.py
│   ├── presets/        # Preset management
│   │   ├── preset_manager.py
│   │   └── defaults/
│   ├── nle_integration/ # NLE timeline support
│   │   ├── xml_parser.py
│   │   ├── edl_parser.py
│   │   └── timeline_manager.py
│   ├── utils/          # Utility functions
│   │   ├── config.py
│   │   ├── metadata.py
│   │   └── file_manager.py
│   ├── main.py         # Main application class
│   └── cli.py          # Command line interface
├── tests/              # Test suite
├── requirements.txt
├── setup.py
└── README.md
```

## Supported Formats

### LOG Formats
- Sony: S-Log2, S-Log3, S-Gamut/S-Gamut3
- Panasonic: V-Log, V-Gamut
- Canon: C-Log, C-Log2, C-Log3, Cinema Gamut
- RED: Log3G10, REDWideGamut
- ARRI: LogC3, LogC4, ALEXA Wide Gamut
- DJI: D-Log, D-Gamut
- Blackmagic: Blackmagic Film, Gen 5 Film
- Fujifilm: F-Log, F-Log2

### Video Formats
- ProRes (422, 4444)
- H.264 / H.265
- MXF, MOV, MP4
- R3D, BRAW

### Timeline Formats
- Final Cut Pro X (FCPXML)
- Adobe Premiere Pro XML
- CMX 3600 EDL
- DaVinci Resolve XML

## Performance Targets

- Frame analysis: < 50ms per frame
- Full correction: < 100ms CPU, < 20ms GPU
- Batch throughput: 10+ files/minute

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_core.py
```

### Code Structure

The codebase follows a modular architecture:

- **Core**: Handles video I/O, LOG detection, and color transforms
- **Algorithms**: Individual correction algorithms (white balance, exposure, etc.)
- **Scopes**: Video scope generation and analysis
- **Presets**: Preset management and application
- **NLE Integration**: Timeline parsing and export
- **Utils**: Configuration, metadata, and file management

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please read CONTRIBUTING.md for guidelines.
