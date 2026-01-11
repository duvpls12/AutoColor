"""
Room Type Detection

ML-based classifier to identify room types in real estate footage.
Different room types have different ideal color temperature targets:

- Kitchen/Bathroom: 4000-5500K (clean, spa-like whites)
- Living Room/Bedroom: 2700-3500K (warm, inviting)
- Exterior/Pool: 5600K (daylight balanced)
- Garage/Utility: Neutral, functional

Note: This module provides a simplified heuristic-based approach.
For production use, integrate a trained ML model (YOLO, ResNet, etc.)
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple, Optional, Dict, List

import numpy as np
import cv2


class RoomType(Enum):
    """Room type classifications."""
    KITCHEN = auto()
    BATHROOM = auto()
    LIVING_ROOM = auto()
    BEDROOM = auto()
    DINING_ROOM = auto()
    OFFICE = auto()
    HALLWAY = auto()
    EXTERIOR = auto()
    POOL = auto()
    GARAGE = auto()
    UTILITY = auto()
    UNKNOWN = auto()


@dataclass
class RoomDetectionResult:
    """Room type detection results."""
    room_type: RoomType
    confidence: float
    secondary_type: Optional[RoomType]
    features_detected: List[str]
    recommended_color_temp: int


# Recommended color temperatures by room type
ROOM_COLOR_TEMPS = {
    RoomType.KITCHEN: 4500,
    RoomType.BATHROOM: 5000,
    RoomType.LIVING_ROOM: 3200,
    RoomType.BEDROOM: 2700,
    RoomType.DINING_ROOM: 3000,
    RoomType.OFFICE: 4500,
    RoomType.HALLWAY: 4000,
    RoomType.EXTERIOR: 5600,
    RoomType.POOL: 5600,
    RoomType.GARAGE: 5000,
    RoomType.UTILITY: 5000,
    RoomType.UNKNOWN: 5000,
}


def detect_room_type(
    frame_rgb: np.ndarray,
    use_ml: bool = False
) -> RoomDetectionResult:
    """
    Detect room type from frame.

    Uses heuristic-based detection by default.
    Set use_ml=True to use ML model (requires trained model).

    Args:
        frame_rgb: Input frame (float32 0-1)
        use_ml: Whether to use ML model

    Returns:
        RoomDetectionResult with classification
    """
    if use_ml:
        return _detect_room_ml(frame_rgb)
    else:
        return _detect_room_heuristic(frame_rgb)


def _detect_room_heuristic(frame_rgb: np.ndarray) -> RoomDetectionResult:
    """Heuristic-based room detection."""
    features = []
    scores = {rt: 0.0 for rt in RoomType}

    # Analyze frame characteristics
    h, w = frame_rgb.shape[:2]

    # 1. Check for exterior indicators
    sky_score = _detect_sky(frame_rgb)
    if sky_score > 0.1:
        scores[RoomType.EXTERIOR] += sky_score * 3
        features.append("sky_detected")

    # 2. Check for water (pool)
    water_score = _detect_water(frame_rgb)
    if water_score > 0.1:
        scores[RoomType.POOL] += water_score * 3
        features.append("water_detected")

    # 3. Analyze dominant colors
    dominant_colors = _get_dominant_colors(frame_rgb)

    # White/neutral dominant -> kitchen/bathroom/garage
    if dominant_colors['white'] > 0.3:
        scores[RoomType.KITCHEN] += dominant_colors['white']
        scores[RoomType.BATHROOM] += dominant_colors['white']
        scores[RoomType.GARAGE] += dominant_colors['white'] * 0.5
        features.append("white_surfaces")

    # Warm/wood tones -> living/bedroom/dining
    if dominant_colors['warm'] > 0.2:
        scores[RoomType.LIVING_ROOM] += dominant_colors['warm']
        scores[RoomType.BEDROOM] += dominant_colors['warm']
        scores[RoomType.DINING_ROOM] += dominant_colors['warm']
        features.append("warm_tones")

    # 4. Check for specific elements

    # Reflective surfaces (tile, metal) -> kitchen/bathroom
    reflective_score = _detect_reflective_surfaces(frame_rgb)
    if reflective_score > 0.1:
        scores[RoomType.KITCHEN] += reflective_score
        scores[RoomType.BATHROOM] += reflective_score
        features.append("reflective_surfaces")

    # Green/plants -> living room or exterior
    green_score = _detect_greenery(frame_rgb)
    if green_score > 0.1:
        scores[RoomType.LIVING_ROOM] += green_score * 0.5
        scores[RoomType.EXTERIOR] += green_score
        features.append("greenery")

    # 5. Brightness analysis
    avg_brightness = np.mean(frame_rgb)

    # Very bright -> kitchen, bathroom, or exterior
    if avg_brightness > 0.6:
        scores[RoomType.KITCHEN] += 0.2
        scores[RoomType.BATHROOM] += 0.2
        scores[RoomType.EXTERIOR] += 0.2

    # Darker -> bedroom, living room
    elif avg_brightness < 0.4:
        scores[RoomType.BEDROOM] += 0.2
        scores[RoomType.LIVING_ROOM] += 0.2

    # Find highest scoring room type
    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]

    # Normalize confidence
    total_score = sum(scores.values())
    confidence = best_score / total_score if total_score > 0 else 0.5

    # Find secondary type
    scores_sorted = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    secondary = scores_sorted[1][0] if len(scores_sorted) > 1 else None

    # Get recommended color temp
    rec_temp = ROOM_COLOR_TEMPS.get(best_type, 5000)

    return RoomDetectionResult(
        room_type=best_type,
        confidence=min(confidence, 0.9),  # Cap confidence for heuristic
        secondary_type=secondary,
        features_detected=features,
        recommended_color_temp=rec_temp
    )


def _detect_room_ml(frame_rgb: np.ndarray) -> RoomDetectionResult:
    """
    ML-based room detection.

    Placeholder for ML model integration.
    In production, load a trained classification model here.
    """
    # TODO: Integrate trained model
    # Example integration points:
    # - YOLO for object detection
    # - ResNet/EfficientNet for classification
    # - Custom scene classifier

    # Fall back to heuristic for now
    result = _detect_room_heuristic(frame_rgb)
    result.confidence *= 0.8  # Lower confidence without ML
    return result


def _detect_sky(frame_rgb: np.ndarray) -> float:
    """Detect presence of sky in frame."""
    # Focus on upper portion
    h = frame_rgb.shape[0]
    upper = frame_rgb[:h // 3, :, :]

    # Sky is typically bright and blue
    avg_b = np.mean(upper[:, :, 2])
    avg_r = np.mean(upper[:, :, 0])
    avg_g = np.mean(upper[:, :, 1])

    # Blue dominant and bright
    if avg_b > 0.5 and avg_b > avg_r and avg_b > avg_g * 0.9:
        return min((avg_b - 0.5) * 2, 1.0)

    # Gray sky (overcast)
    if np.mean(upper) > 0.7 and np.std(upper) < 0.1:
        return 0.5

    return 0.0


def _detect_water(frame_rgb: np.ndarray) -> float:
    """Detect presence of water/pool."""
    # Water is typically cyan/blue
    avg_b = np.mean(frame_rgb[:, :, 2])
    avg_g = np.mean(frame_rgb[:, :, 1])
    avg_r = np.mean(frame_rgb[:, :, 0])

    # Cyan/turquoise detection
    if avg_b > 0.4 and avg_g > 0.4 and avg_b > avg_r * 1.3 and avg_g > avg_r * 1.2:
        return min((avg_b + avg_g) / 2 - avg_r, 1.0)

    return 0.0


def _get_dominant_colors(frame_rgb: np.ndarray) -> Dict[str, float]:
    """Analyze dominant color categories."""
    # Calculate in HSV
    frame_uint8 = (np.clip(frame_rgb, 0, 1) * 255).astype(np.uint8)
    hsv = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2HSV)

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    total = h.size

    # White/neutral (low saturation, high value)
    white_mask = (s < 50) & (v > 180)
    white_score = np.sum(white_mask) / total

    # Warm tones (red-orange-yellow hue, medium saturation)
    warm_mask = ((h < 30) | (h > 170)) & (s > 30) & (v > 50)
    warm_score = np.sum(warm_mask) / total

    # Cool tones (blue-cyan hue)
    cool_mask = (h > 90) & (h < 140) & (s > 30)
    cool_score = np.sum(cool_mask) / total

    # Green
    green_mask = (h > 35) & (h < 85) & (s > 30)
    green_score = np.sum(green_mask) / total

    return {
        'white': float(white_score),
        'warm': float(warm_score),
        'cool': float(cool_score),
        'green': float(green_score)
    }


def _detect_reflective_surfaces(frame_rgb: np.ndarray) -> float:
    """Detect reflective surfaces (tile, metal, glass)."""
    # Reflective surfaces have high local variance/specular highlights
    gray = np.mean(frame_rgb, axis=2)

    # Find specular highlights (very bright spots)
    highlights = gray > 0.95
    highlight_ratio = np.sum(highlights) / gray.size

    # High contrast local regions
    kernel = np.ones((5, 5)) / 25
    gray_uint8 = (gray * 255).astype(np.uint8)
    local_mean = cv2.filter2D(gray_uint8, -1, kernel)
    local_var = cv2.filter2D((gray_uint8 - local_mean) ** 2, -1, kernel)

    high_var_ratio = np.sum(local_var > 1000) / gray.size

    return min(highlight_ratio * 5 + high_var_ratio * 2, 1.0)


def _detect_greenery(frame_rgb: np.ndarray) -> float:
    """Detect plants/greenery in frame."""
    frame_uint8 = (np.clip(frame_rgb, 0, 1) * 255).astype(np.uint8)
    hsv = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2HSV)

    # Green detection in HSV
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = np.sum(mask > 0) / mask.size

    return float(green_ratio)


def get_room_grading_preset(room_type: RoomType) -> Dict[str, float]:
    """
    Get recommended grading settings for room type.

    Args:
        room_type: Detected room type

    Returns:
        Dict with recommended grading parameters
    """
    presets = {
        RoomType.KITCHEN: {
            'target_color_temp': 4500,
            'saturation': 0.90,
            'contrast': 1.05,
            'warmth': -0.05
        },
        RoomType.BATHROOM: {
            'target_color_temp': 5000,
            'saturation': 0.85,
            'contrast': 1.05,
            'warmth': -0.05
        },
        RoomType.LIVING_ROOM: {
            'target_color_temp': 3200,
            'saturation': 0.95,
            'contrast': 1.0,
            'warmth': 0.1
        },
        RoomType.BEDROOM: {
            'target_color_temp': 2700,
            'saturation': 0.92,
            'contrast': 0.98,
            'warmth': 0.15
        },
        RoomType.DINING_ROOM: {
            'target_color_temp': 3000,
            'saturation': 0.95,
            'contrast': 1.02,
            'warmth': 0.1
        },
        RoomType.EXTERIOR: {
            'target_color_temp': 5600,
            'saturation': 1.0,
            'contrast': 1.05,
            'warmth': 0.0
        },
        RoomType.POOL: {
            'target_color_temp': 5600,
            'saturation': 1.05,
            'contrast': 1.08,
            'warmth': -0.05
        },
    }

    return presets.get(room_type, {
        'target_color_temp': 5000,
        'saturation': 0.95,
        'contrast': 1.0,
        'warmth': 0.0
    })
