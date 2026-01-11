"""
Main Color Correction Pipeline

Orchestrates all correction algorithms in proper order:
1. LOG detection and conversion to linear
2. Exposure normalization
3. White balance correction
4. Color cast removal
5. Window detection and correction
6. Skin tone protection
7. Final look/style application
8. Gamut conversion to Rec.709
9. Output gamma encoding
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, List, Dict, Any, Callable
import time

import numpy as np

from .log_detection import detect_log_format, LogProfile, LogFormat, ColorGamut
from .log_transforms import (
    get_transform_functions,
    apply_matrix,
    linear_to_rec709,
    linear_to_srgb,
)
from .lut_engine import LUT3D, generate_lut_from_pipeline


class ProcessingMode(Enum):
    """Processing mode options."""
    AUTO = auto()           # Full automatic
    ASSISTED = auto()       # Auto with manual refinement
    MANUAL = auto()         # Manual control only


@dataclass
class PipelineSettings:
    """Configuration for the color pipeline."""
    mode: ProcessingMode = ProcessingMode.AUTO

    # Auto correction toggles
    auto_log_detection: bool = True
    auto_exposure: bool = True
    auto_white_balance: bool = True
    auto_color_cast_removal: bool = True
    auto_window_correction: bool = True
    auto_skin_protection: bool = True

    # Target values (IRE scale: 0-100)
    target_black_ire: float = 5.0
    target_white_ire: float = 90.0

    # Window correction
    window_target_brightness: float = 0.95
    window_feather_pixels: int = 20

    # Look/style adjustments
    contrast: float = 1.0        # 0.5 to 1.5
    saturation: float = 0.95     # Slight desaturation for luxury look
    warmth: float = 0.0          # -1 to 1, negative = cool

    # Output settings
    output_gamma: str = "rec709"  # rec709, srgb, linear

    # Manual overrides
    log_format_override: Optional[LogFormat] = None
    gamut_override: Optional[ColorGamut] = None
    exposure_override: Optional[float] = None
    white_balance_override: Optional[tuple] = None  # (r_mult, g_mult, b_mult)


@dataclass
class ExposureCorrection:
    """Exposure correction parameters."""
    gain: float           # Multiplier for linear light
    lift: float           # Offset added after gain
    gamma: float          # Power curve adjustment (1.0 = none)
    highlight_recovery: float  # Rolloff for highlights
    shadow_lift: float    # Additional shadow boost


@dataclass
class WhiteBalanceCorrection:
    """White balance correction parameters."""
    r_multiplier: float
    g_multiplier: float
    b_multiplier: float
    detected_color_temp: Optional[int]  # Kelvin
    confidence: float
    method_used: str


@dataclass
class PipelineResult:
    """Results from pipeline processing."""
    output_frame: np.ndarray
    log_profile: Optional[LogProfile] = None
    exposure_correction: Optional[ExposureCorrection] = None
    white_balance_correction: Optional[WhiteBalanceCorrection] = None
    color_cast_detected: bool = False
    windows_detected: int = 0
    skin_detected: bool = False
    processing_time_ms: float = 0.0
    confidence_score: float = 0.0
    warnings: List[str] = field(default_factory=list)


class ColorPipeline:
    """
    Main color correction pipeline.

    Orchestrates all correction algorithms in the proper order
    to produce professional-quality color grading optimized for
    real estate media.

    Usage:
        pipeline = ColorPipeline(settings)
        result = pipeline.process_frame(frame_rgb, video_metadata)
    """

    def __init__(self, settings: Optional[PipelineSettings] = None):
        """
        Initialize the color pipeline.

        Args:
            settings: Pipeline configuration (uses defaults if None)
        """
        self.settings = settings or PipelineSettings()
        self._log_profile: Optional[LogProfile] = None
        self._cached_corrections: Dict[str, Any] = {}

    def process_frame(
        self,
        frame_rgb: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
        use_cached_corrections: bool = False
    ) -> PipelineResult:
        """
        Process a single frame through the correction pipeline.

        Args:
            frame_rgb: Input frame as float32 0-1 RGB
            metadata: Video metadata dict from VideoProcessor
            use_cached_corrections: Use previously calculated corrections

        Returns:
            PipelineResult with corrected frame and diagnostics
        """
        start_time = time.perf_counter()

        warnings: List[str] = []
        frame = frame_rgb.copy().astype(np.float32)

        # Ensure input is in valid range
        frame = np.clip(frame, 0, 1)

        # Step 1: LOG Detection and Linearization
        log_profile = self._process_log_detection(frame, metadata, warnings)
        if log_profile and log_profile.log_format != LogFormat.REC709:
            frame = self._linearize_frame(frame, log_profile, warnings)

        # Step 2: Exposure Correction
        exposure_correction = None
        if self.settings.auto_exposure:
            if use_cached_corrections and 'exposure' in self._cached_corrections:
                exposure_correction = self._cached_corrections['exposure']
            else:
                exposure_correction = self._calculate_exposure_correction(frame)
                self._cached_corrections['exposure'] = exposure_correction
            frame = self._apply_exposure_correction(frame, exposure_correction)

        # Step 3: White Balance
        wb_correction = None
        if self.settings.auto_white_balance:
            if use_cached_corrections and 'white_balance' in self._cached_corrections:
                wb_correction = self._cached_corrections['white_balance']
            else:
                wb_correction = self._detect_white_balance(frame)
                self._cached_corrections['white_balance'] = wb_correction
            frame = self._apply_white_balance(frame, wb_correction)

            if wb_correction.confidence < 0.5:
                warnings.append("Low confidence white balance - consider manual adjustment")

        # Step 4: Color Cast Removal
        color_cast_detected = False
        if self.settings.auto_color_cast_removal:
            cast_result = self._remove_color_cast(frame)
            frame = cast_result[0]
            color_cast_detected = cast_result[1]

        # Step 5: Window Correction
        windows_detected = 0
        if self.settings.auto_window_correction:
            frame, windows_detected = self._apply_window_correction(frame)

        # Step 6: Skin Tone Protection
        skin_detected = False
        skin_original = None
        skin_mask = None
        if self.settings.auto_skin_protection:
            skin_mask = self._detect_skin_pixels(frame)
            if np.sum(skin_mask) > 1000:
                skin_detected = True
                skin_original = frame.copy()

        # Step 7: Apply Look/Style
        frame = self._apply_look(frame)

        # Step 8: Restore skin tones if detected
        if skin_detected and skin_original is not None and skin_mask is not None:
            frame = self._protect_skin_tones(skin_original, frame, skin_mask)

        # Step 9: Output Gamma
        frame = self._apply_output_gamma(frame)

        # Calculate processing time and confidence
        processing_time = (time.perf_counter() - start_time) * 1000

        confidence = self._calculate_confidence(
            log_profile, exposure_correction, wb_correction,
            color_cast_detected, windows_detected
        )

        return PipelineResult(
            output_frame=frame,
            log_profile=log_profile,
            exposure_correction=exposure_correction,
            white_balance_correction=wb_correction,
            color_cast_detected=color_cast_detected,
            windows_detected=windows_detected,
            skin_detected=skin_detected,
            processing_time_ms=processing_time,
            confidence_score=confidence,
            warnings=warnings,
        )

    def _process_log_detection(
        self,
        frame: np.ndarray,
        metadata: Optional[Dict[str, Any]],
        warnings: List[str]
    ) -> Optional[LogProfile]:
        """Detect LOG format from metadata or override."""
        if not self.settings.auto_log_detection:
            return None

        # Check for manual override
        if self.settings.log_format_override:
            gamut = self.settings.gamut_override or ColorGamut.REC709
            return LogProfile(
                log_format=self.settings.log_format_override,
                color_gamut=gamut,
                detection_confidence=1.0,
                detection_method="manual_override"
            )

        # Auto-detect from metadata
        if metadata:
            profile = detect_log_format(metadata.get('path', ''), metadata)
            self._log_profile = profile
            return profile

        return None

    def _linearize_frame(
        self,
        frame: np.ndarray,
        profile: LogProfile,
        warnings: List[str]
    ) -> np.ndarray:
        """Convert LOG-encoded frame to linear light."""
        decode_func, gamut_matrix = get_transform_functions(
            profile.log_format,
            profile.color_gamut
        )

        if decode_func:
            # Decode LOG to linear
            frame = decode_func(frame)
            # Convert gamut to Rec.709
            frame = apply_matrix(frame, gamut_matrix)
        else:
            warnings.append(f"Unknown LOG format: {profile.log_format}")

        return np.clip(frame, 0, None).astype(np.float32)

    def _calculate_exposure_correction(self, frame: np.ndarray) -> ExposureCorrection:
        """Calculate exposure correction to hit target IRE values."""
        # Calculate luminance
        luma = 0.2126 * frame[:, :, 0] + 0.7152 * frame[:, :, 1] + 0.0722 * frame[:, :, 2]

        # Get current black and white points (1st and 99th percentile)
        current_black = np.percentile(luma, 1)
        current_white = np.percentile(luma, 99)

        # Target values (convert from IRE to 0-1)
        target_black = self.settings.target_black_ire / 100
        target_white = self.settings.target_white_ire / 100

        # Avoid division by zero
        if current_white - current_black < 0.01:
            return ExposureCorrection(1.0, 0.0, 1.0, 0.0, 0.0)

        # Calculate gain and lift
        gain = (target_white - target_black) / (current_white - current_black)
        lift = target_black - (current_black * gain)

        # Clamp to reasonable range
        gain = np.clip(gain, 0.5, 3.0)
        lift = np.clip(lift, -0.2, 0.2)

        return ExposureCorrection(
            gain=float(gain),
            lift=float(lift),
            gamma=1.0,
            highlight_recovery=0.0,
            shadow_lift=0.0
        )

    def _apply_exposure_correction(
        self,
        frame: np.ndarray,
        correction: ExposureCorrection
    ) -> np.ndarray:
        """Apply exposure correction to frame."""
        # Check for manual override
        if self.settings.exposure_override is not None:
            frame = frame * self.settings.exposure_override
        else:
            frame = frame * correction.gain + correction.lift

        # Apply gamma if not 1.0
        if correction.gamma != 1.0:
            frame = np.power(np.clip(frame, 0, None), correction.gamma)

        # Soft highlight recovery (shoulder rolloff)
        if correction.highlight_recovery > 0:
            threshold = 0.85
            mask = frame > threshold
            compressed = threshold + (frame - threshold) * (1 - correction.highlight_recovery)
            frame = np.where(mask, compressed, frame)

        return np.clip(frame, 0, 1).astype(np.float32)

    def _detect_white_balance(self, frame: np.ndarray) -> WhiteBalanceCorrection:
        """Detect white balance from brightest neutral pixels."""
        # Check for manual override
        if self.settings.white_balance_override:
            r, g, b = self.settings.white_balance_override
            return WhiteBalanceCorrection(
                r_multiplier=r,
                g_multiplier=g,
                b_multiplier=b,
                detected_color_temp=5600,
                confidence=1.0,
                method_used="manual_override"
            )

        # Convert to uint8 for OpenCV HSV conversion
        import cv2
        frame_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        hsv = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2HSV)

        saturation = hsv[:, :, 1] / 255.0
        value = hsv[:, :, 2] / 255.0

        # Find neutral bright pixels (low saturation, high brightness)
        saturation_threshold = 0.15
        brightness_threshold = 0.7

        neutral_mask = (saturation < saturation_threshold) & (value > brightness_threshold)

        if np.sum(neutral_mask) < 100:
            # Fallback to gray world
            return self._gray_world_correction(frame)

        # Extract neutral pixels
        neutral_pixels = frame[neutral_mask]

        # Use 95th percentile to avoid specular highlights
        r_ref = np.percentile(neutral_pixels[:, 0], 95)
        g_ref = np.percentile(neutral_pixels[:, 1], 95)
        b_ref = np.percentile(neutral_pixels[:, 2], 95)

        # Calculate correction to make reference white
        max_ref = max(r_ref, g_ref, b_ref)

        r_mult = max_ref / max(r_ref, 0.001)
        g_mult = max_ref / max(g_ref, 0.001)
        b_mult = max_ref / max(b_ref, 0.001)

        # Estimate color temperature
        color_temp = self._estimate_color_temp(r_mult, g_mult, b_mult)

        return WhiteBalanceCorrection(
            r_multiplier=float(r_mult),
            g_multiplier=float(g_mult),
            b_multiplier=float(b_mult),
            detected_color_temp=color_temp,
            confidence=min(np.sum(neutral_mask) / 10000, 1.0),
            method_used="brightest_neutral"
        )

    def _gray_world_correction(self, frame: np.ndarray) -> WhiteBalanceCorrection:
        """Gray world white balance fallback."""
        avg_r = np.mean(frame[:, :, 0])
        avg_g = np.mean(frame[:, :, 1])
        avg_b = np.mean(frame[:, :, 2])

        avg_all = (avg_r + avg_g + avg_b) / 3

        return WhiteBalanceCorrection(
            r_multiplier=float(avg_all / max(avg_r, 0.001)),
            g_multiplier=float(avg_all / max(avg_g, 0.001)),
            b_multiplier=float(avg_all / max(avg_b, 0.001)),
            detected_color_temp=None,
            confidence=0.5,
            method_used="gray_world"
        )

    def _estimate_color_temp(self, r_mult: float, g_mult: float, b_mult: float) -> int:
        """Estimate original color temperature from required correction."""
        rb_ratio = r_mult / max(b_mult, 0.001)

        if rb_ratio > 1.2:
            return 7000 + int((rb_ratio - 1.2) * 2000)  # Cool source
        elif rb_ratio < 0.8:
            return 3200 - int((0.8 - rb_ratio) * 1000)  # Warm source
        else:
            return 5600  # Near daylight

    def _apply_white_balance(
        self,
        frame: np.ndarray,
        correction: WhiteBalanceCorrection
    ) -> np.ndarray:
        """Apply white balance correction."""
        result = frame.copy()
        result[:, :, 0] *= correction.r_multiplier
        result[:, :, 1] *= correction.g_multiplier
        result[:, :, 2] *= correction.b_multiplier
        return np.clip(result, 0, 1).astype(np.float32)

    def _remove_color_cast(self, frame: np.ndarray) -> tuple:
        """Detect and remove color cast."""
        # Calculate per-channel means
        r_mean = np.mean(frame[:, :, 0])
        g_mean = np.mean(frame[:, :, 1])
        b_mean = np.mean(frame[:, :, 2])

        overall_mean = (r_mean + g_mean + b_mean) / 3

        # Check for significant cast (>5% deviation)
        r_dev = abs(r_mean - overall_mean) / overall_mean
        g_dev = abs(g_mean - overall_mean) / overall_mean
        b_dev = abs(b_mean - overall_mean) / overall_mean

        has_cast = max(r_dev, g_dev, b_dev) > 0.05

        if has_cast:
            # Gentle correction (50% strength to avoid over-correction)
            strength = 0.5
            r_correction = 1 + (overall_mean / r_mean - 1) * strength
            g_correction = 1 + (overall_mean / g_mean - 1) * strength
            b_correction = 1 + (overall_mean / b_mean - 1) * strength

            result = frame.copy()
            result[:, :, 0] *= r_correction
            result[:, :, 1] *= g_correction
            result[:, :, 2] *= b_correction

            return np.clip(result, 0, 1).astype(np.float32), True

        return frame, False

    def _apply_window_correction(self, frame: np.ndarray) -> tuple:
        """Detect and correct blown-out windows."""
        import cv2

        # Calculate luminance
        luma = 0.2126 * frame[:, :, 0] + 0.7152 * frame[:, :, 1] + 0.0722 * frame[:, :, 2]

        h, w = luma.shape
        total_pixels = h * w

        # Threshold for very bright regions
        luminance_threshold = 0.92
        min_area_pct = 0.5
        max_area_pct = 40.0

        min_area = int(total_pixels * min_area_pct / 100)
        max_area = int(total_pixels * max_area_pct / 100)

        # Find bright regions
        bright_mask = (luma > luminance_threshold).astype(np.uint8)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(
            bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        windows_detected = 0
        result = frame.copy()

        for contour in contours:
            area = cv2.contourArea(contour)

            if min_area < area < max_area:
                x, y, cw, ch = cv2.boundingRect(contour)

                # Aspect ratio check - windows tend to be vertical or square
                aspect = ch / max(cw, 1)
                if not (0.3 < aspect < 3.0):
                    continue

                # Create mask for this region
                mask = np.zeros((h, w), dtype=np.float32)
                cv2.drawContours(mask, [contour], -1, 1.0, -1)

                # Feather the mask
                if self.settings.window_feather_pixels > 0:
                    mask = cv2.GaussianBlur(
                        mask, (0, 0), self.settings.window_feather_pixels
                    )

                # Calculate required reduction
                region_luma = luma[mask > 0.5]
                if len(region_luma) == 0:
                    continue

                avg_luma = np.mean(region_luma)
                if avg_luma < 0.9:
                    continue  # Not actually blown out

                reduction = self.settings.window_target_brightness / max(avg_luma, 0.01)
                reduction = np.clip(reduction, 0.3, 1.0)

                # Apply reduction with feathered mask
                mask_3ch = mask[:, :, np.newaxis]
                result = result * (1 - mask_3ch) + result * reduction * mask_3ch

                windows_detected += 1

        return np.clip(result, 0, 1).astype(np.float32), windows_detected

    def _detect_skin_pixels(self, frame: np.ndarray) -> np.ndarray:
        """Detect skin tone pixels using YCbCr color space."""
        import cv2

        # Convert to uint8 for OpenCV
        frame_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)

        # Convert to YCbCr
        ycbcr = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2YCrCb)

        # Skin detection in YCbCr space
        # Typical skin: Y > 80, 133 < Cr < 173, 77 < Cb < 127
        y, cr, cb = ycbcr[:, :, 0], ycbcr[:, :, 1], ycbcr[:, :, 2]

        skin_mask = (
            (y > 80) &
            (cr > 133) & (cr < 173) &
            (cb > 77) & (cb < 127)
        )

        return skin_mask

    def _protect_skin_tones(
        self,
        original: np.ndarray,
        processed: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """Blend original skin tones back into processed image."""
        import cv2

        # Expand mask slightly and feather
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_uint8 = mask.astype(np.uint8)
        mask_expanded = cv2.dilate(mask_uint8, kernel)
        mask_feathered = cv2.GaussianBlur(mask_expanded.astype(np.float32), (0, 0), 3)

        # Blend original skin with processed
        mask_3ch = mask_feathered[:, :, np.newaxis]
        blend_strength = 0.7  # How much to preserve original skin

        result = processed * (1 - mask_3ch * blend_strength) + original * (mask_3ch * blend_strength)

        return np.clip(result, 0, 1).astype(np.float32)

    def _apply_look(self, frame: np.ndarray) -> np.ndarray:
        """Apply contrast, saturation, and warmth adjustments."""
        import cv2

        result = frame.copy()

        # Contrast (pivot around middle gray)
        if self.settings.contrast != 1.0:
            result = 0.5 + (result - 0.5) * self.settings.contrast

        # Saturation
        if self.settings.saturation != 1.0:
            # Calculate luminance
            luma = 0.2126 * result[:, :, 0] + 0.7152 * result[:, :, 1] + 0.0722 * result[:, :, 2]
            luma_3ch = np.stack([luma, luma, luma], axis=-1)
            result = luma_3ch + self.settings.saturation * (result - luma_3ch)

        # Warmth (red/blue balance)
        if self.settings.warmth != 0:
            if self.settings.warmth > 0:
                result[:, :, 0] *= (1 + self.settings.warmth * 0.1)  # Add red
                result[:, :, 2] *= (1 - self.settings.warmth * 0.05)  # Reduce blue
            else:
                result[:, :, 0] *= (1 + self.settings.warmth * 0.05)  # Reduce red
                result[:, :, 2] *= (1 - self.settings.warmth * 0.1)  # Add blue

        return np.clip(result, 0, 1).astype(np.float32)

    def _apply_output_gamma(self, frame: np.ndarray) -> np.ndarray:
        """Apply output transfer function."""
        if self.settings.output_gamma == "linear":
            return frame
        elif self.settings.output_gamma == "srgb":
            return linear_to_srgb(frame)
        else:  # rec709
            return linear_to_rec709(frame)

    def _calculate_confidence(
        self,
        log_profile: Optional[LogProfile],
        exposure: Optional[ExposureCorrection],
        wb: Optional[WhiteBalanceCorrection],
        color_cast: bool,
        windows: int
    ) -> float:
        """Calculate overall confidence score for auto corrections."""
        scores = []

        if log_profile:
            scores.append(log_profile.detection_confidence)

        if wb:
            scores.append(wb.confidence)

        # Exposure confidence based on gain range
        if exposure:
            if 0.7 < exposure.gain < 1.5:
                scores.append(0.9)
            else:
                scores.append(0.6)

        if not scores:
            return 0.5

        return sum(scores) / len(scores)

    def generate_correction_lut(
        self,
        sample_frame: np.ndarray,
        metadata: Dict[str, Any],
        lut_size: int = 33
    ) -> LUT3D:
        """
        Generate a LUT that captures this pipeline's corrections.

        Useful for:
        - Applying same correction to multiple clips
        - Exporting correction to other software
        - Real-time preview with pre-baked LUT

        Args:
            sample_frame: Reference frame for analysis
            metadata: Video metadata
            lut_size: LUT resolution (33 recommended)

        Returns:
            LUT3D object
        """
        # Process sample frame to cache corrections
        self.process_frame(sample_frame, metadata)

        # Create pipeline function that uses cached corrections
        def pipeline_func(frame: np.ndarray) -> np.ndarray:
            result = self.process_frame(frame, metadata, use_cached_corrections=True)
            return result.output_frame

        return generate_lut_from_pipeline(
            pipeline_func,
            size=lut_size,
            title="RealGrade Auto Grade"
        )

    def reset_cached_corrections(self):
        """Clear cached correction values."""
        self._cached_corrections.clear()

    def load_preset(self, preset_name: str):
        """
        Load a preset configuration.

        Args:
            preset_name: Name of the preset to load
        """
        from ..presets.preset_manager import PresetManager
        manager = PresetManager()
        preset = manager.load_preset(preset_name)
        if preset:
            self.apply_preset(preset)

    def apply_preset(self, preset: Dict[str, Any]):
        """
        Apply preset settings to the pipeline.

        Args:
            preset: Preset dictionary with settings
        """
        settings = preset.get('settings', {})

        if 'contrast' in settings:
            self.settings.contrast = settings['contrast']
        if 'saturation' in settings:
            self.settings.saturation = settings['saturation']
        if 'warmth' in settings:
            self.settings.warmth = settings['warmth']
        if 'target_black_ire' in settings:
            self.settings.target_black_ire = settings['target_black_ire']
        if 'target_white_ire' in settings:
            self.settings.target_white_ire = settings['target_white_ire']
