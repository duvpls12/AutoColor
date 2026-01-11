"""
RealGrade Pro - Automatic Color Grading for Real Estate Media
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README for long description
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="realgrade-pro",
    version="1.0.0",
    author="WorldClass Creative",
    author_email="support@worldclasscreative.com",
    description="Automatic Color Grading for Real Estate Media",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/worldclasscreative/realgrade-pro",
    package_dir={"": "."},
    packages=find_packages(where="."),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: End Users/Desktop",
        "Topic :: Multimedia :: Video",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.11",
    install_requires=[
        "av>=12.0.0",
        "numpy>=1.26.0",
        "opencv-python>=4.9.0",
        "colour-science>=0.4.4",
        "scipy>=1.12.0",
        "PySide6>=6.6.0",
        "opentimelineio>=0.16.0",
        "pymediainfo>=6.1.0",
        "pillow>=10.2.0",
        "watchdog>=4.0.0",
    ],
    extras_require={
        "gpu": ["cupy-cuda12x>=13.0.0"],
        "ml": ["torch>=2.2.0", "torchvision>=0.17.0", "ultralytics>=8.1.0"],
        "dev": ["pytest>=8.0.0", "pytest-cov>=4.1.0", "black>=24.0.0", "mypy>=1.8.0"],
    },
    entry_points={
        "console_scripts": [
            "realgrade=src.main:main",
            "realgrade-cli=src.cli:main",
        ],
        "gui_scripts": [
            "realgrade-gui=src.main:main_gui",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["resources/**/*", "src/presets/defaults/*.json"],
    },
)
