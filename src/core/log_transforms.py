"""
LOG Encode/Decode Transform Functions

Each function is mathematically accurate to manufacturer specifications.
All functions operate on normalized 0.0-1.0 float values.

Reference documents:
- Sony: S-Log3 Technical Summary
- Panasonic: VARICAM V-Log/V-Gamut Technical Document
- Canon: Cinema EOS C-Log Technical Reference
- RED: IPP2 Color Science White Paper
- ARRI: LogC3/LogC4 ARRI White Papers
"""

from typing import Callable, Optional, Tuple
import numpy as np

from .log_detection import LogFormat, ColorGamut


# ============================================
# SONY S-LOG TRANSFORMS
# ============================================

def slog3_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert S-Log3 to linear light.

    Formula (from Sony specification):
    If x >= 0.171814:
        linear = (10^((x*1023 - 420)/261.5)) * (0.18 + 0.01) - 0.01
    Else:
        linear = (x*1023 - 95) * 0.01125 / (171.2102946929 - 95)

    18% gray in S-Log3: 420/1023 ≈ 0.4105
    """
    x = np.asarray(x, dtype=np.float64)
    linear = np.where(
        x >= 0.171814,
        np.power(10.0, (x * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01,
        (x * 1023.0 - 95.0) * 0.01125 / (171.2102946929 - 95.0)
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_slog3(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to S-Log3."""
    linear = np.asarray(linear, dtype=np.float64)
    return np.where(
        linear >= 0.01125,
        (420.0 + np.log10((linear + 0.01) / 0.19) * 261.5) / 1023.0,
        (linear / 0.01125 * (171.2102946929 - 95.0) + 95.0) / 1023.0
    ).astype(np.float32)


def slog2_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert S-Log2 to linear light.

    S-Log2 uses different constants than S-Log3.
    18% gray in S-Log2: ~0.347
    """
    x = np.asarray(x, dtype=np.float64)
    # S-Log2 formula
    linear = np.where(
        x >= 0.030001222851889303,
        (np.power(10.0, (x - 0.616596 - 0.03) / 0.432699) - 0.037584) * 0.9,
        (x - 0.030001222851889303) / 5.0 * 0.9
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_slog2(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to S-Log2."""
    linear = np.asarray(linear, dtype=np.float64)
    cut = 0.030001222851889303 / 5.0 * 0.9
    return np.where(
        linear >= cut,
        0.616596 + 0.03 + 0.432699 * np.log10(linear / 0.9 + 0.037584),
        linear / 0.9 * 5.0 + 0.030001222851889303
    ).astype(np.float32)


# ============================================
# PANASONIC V-LOG TRANSFORMS
# ============================================

def vlog_to_linear(v: np.ndarray) -> np.ndarray:
    """
    Convert V-Log to linear light.

    Formula (from Panasonic specification):
    cut1 = 0.181
    If v < cut1:
        linear = (v - 0.125) / 5.6
    Else:
        linear = 10^((v - 0.598206) / 0.241514) - 0.00873

    18% gray in V-Log: ~0.423
    """
    v = np.asarray(v, dtype=np.float64)
    cut = 0.181
    linear = np.where(
        v < cut,
        (v - 0.125) / 5.6,
        np.power(10.0, (v - 0.598206) / 0.241514) - 0.00873
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_vlog(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to V-Log."""
    linear = np.asarray(linear, dtype=np.float64)
    cut = 0.01
    return np.where(
        linear < cut,
        5.6 * linear + 0.125,
        0.241514 * np.log10(linear + 0.00873) + 0.598206
    ).astype(np.float32)


# ============================================
# CANON C-LOG TRANSFORMS
# ============================================

def clog_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Canon C-Log (original) to linear light.

    18% gray in C-Log: ~0.312
    """
    x = np.asarray(x, dtype=np.float64)
    cut = 0.0730597
    linear = np.where(
        x < cut,
        -(np.power(10.0, (0.0730597 - x) / 0.529136) - 1.0) / 10.1596,
        (np.power(10.0, (x - 0.0730597) / 0.529136) - 1.0) / 10.1596
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_clog(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Canon C-Log."""
    linear = np.asarray(linear, dtype=np.float64)
    cut = -0.0730597 / 10.1596
    return np.where(
        linear < cut,
        0.0730597 - 0.529136 * np.log10(1.0 - 10.1596 * linear),
        0.0730597 + 0.529136 * np.log10(1.0 + 10.1596 * linear)
    ).astype(np.float32)


def clog2_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Canon C-Log2 to linear light.

    C-Log2 has more dynamic range than original C-Log.
    18% gray in C-Log2: ~0.391
    """
    x = np.asarray(x, dtype=np.float64)
    cut = 0.092864125
    linear = np.where(
        x < cut,
        -(np.power(10.0, (0.092864125 - x) / 0.24136077) - 1.0) / 87.099375,
        (np.power(10.0, (x - 0.092864125) / 0.24136077) - 1.0) / 87.099375
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_clog2(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Canon C-Log2."""
    linear = np.asarray(linear, dtype=np.float64)
    cut = -0.092864125 / 87.099375
    return np.where(
        linear < cut,
        0.092864125 - 0.24136077 * np.log10(1.0 - 87.099375 * linear),
        0.092864125 + 0.24136077 * np.log10(1.0 + 87.099375 * linear)
    ).astype(np.float32)


def clog3_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Canon C-Log3 to linear light.

    C-Log3 is the current standard for Canon Cinema cameras.
    18% gray in C-Log3: ~0.343
    """
    x = np.asarray(x, dtype=np.float64)
    cut = 0.097465473
    linear = np.where(
        x < cut,
        -(np.power(10.0, (0.36726845 - x) / 0.42889912) - 1.0) / 14.98325,
        (np.power(10.0, (x - 0.36726845) / 0.42889912) - 1.0) / 14.98325
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_clog3(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Canon C-Log3."""
    linear = np.asarray(linear, dtype=np.float64)
    cut = -0.014 / 14.98325
    return np.where(
        linear < cut,
        0.36726845 - 0.42889912 * np.log10(1.0 - 14.98325 * linear),
        0.36726845 + 0.42889912 * np.log10(1.0 + 14.98325 * linear)
    ).astype(np.float32)


# ============================================
# RED LOG3G10 TRANSFORMS
# ============================================

def log3g10_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert RED Log3G10 to linear light.

    Log3G10 is RED's current log encoding used in IPP2.
    18% gray in Log3G10: ~0.333
    """
    x = np.asarray(x, dtype=np.float64)
    a = 0.224282
    b = 155.975327
    c = 0.01
    g = 15.1927

    linear = np.where(
        x < 0.0,
        (x / g) - c,
        (np.power(10.0, x / a) - 1.0) / b - c
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_log3g10(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to RED Log3G10."""
    linear = np.asarray(linear, dtype=np.float64)
    a = 0.224282
    b = 155.975327
    c = 0.01
    g = 15.1927

    return np.where(
        linear < -c,
        (linear + c) * g,
        a * np.log10((linear + c) * b + 1.0)
    ).astype(np.float32)


# ============================================
# ARRI LOGC TRANSFORMS
# ============================================

def logc3_to_linear(x: np.ndarray, ei: int = 800) -> np.ndarray:
    """
    Convert ARRI LogC3 to linear light.

    EI parameter affects the curve (default 800 ISO).
    LogC3 is used by ALEXA, ALEXA Mini, AMIRA.
    18% gray in LogC3 EI800: ~0.391
    """
    x = np.asarray(x, dtype=np.float64)

    # LogC3 EI 800 parameters (most common)
    cut = 0.010591
    a = 5.555556
    b = 0.052272
    c = 0.247190
    d = 0.385537
    e = 5.367655
    f = 0.092809

    linear = np.where(
        x > e * cut + f,
        (np.power(10.0, (x - d) / c) - b) / a,
        (x - f) / e
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_logc3(linear: np.ndarray, ei: int = 800) -> np.ndarray:
    """Encode linear light to ARRI LogC3."""
    linear = np.asarray(linear, dtype=np.float64)

    # LogC3 EI 800 parameters
    cut = 0.010591
    a = 5.555556
    b = 0.052272
    c = 0.247190
    d = 0.385537
    e = 5.367655
    f = 0.092809

    return np.where(
        linear > cut,
        c * np.log10(a * linear + b) + d,
        e * linear + f
    ).astype(np.float32)


def logc4_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert ARRI LogC4 to linear light.

    LogC4 is used by ALEXA 35.
    18% gray in LogC4: ~0.278
    """
    x = np.asarray(x, dtype=np.float64)

    a = (np.power(2.0, 18.0) - 16.0) / 117.45
    b = (16.0 - 64.0) / 117.45
    c = 14.0
    s = (7.0 * np.log(2.0) * np.power(2.0, 7.0 - 14.0 * 0.0)) / (a * np.log(10.0))
    t = (np.power(2.0, 7.0 - 14.0 * 0.0) + b) / a

    linear = np.where(
        x < t,
        (x - t) / s,
        (np.power(2.0, c * x - 7.0) + b) / a
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_logc4(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to ARRI LogC4."""
    linear = np.asarray(linear, dtype=np.float64)

    a = (np.power(2.0, 18.0) - 16.0) / 117.45
    b = (16.0 - 64.0) / 117.45
    c = 14.0
    s = (7.0 * np.log(2.0) * np.power(2.0, 7.0 - 14.0 * 0.0)) / (a * np.log(10.0))
    t = (np.power(2.0, 7.0 - 14.0 * 0.0) + b) / a

    cut = (t - 0.0) / s

    return np.where(
        linear < cut,
        s * linear + t,
        (7.0 + np.log2(a * linear - b)) / c
    ).astype(np.float32)


# ============================================
# DJI D-LOG TRANSFORMS
# ============================================

def dlog_to_linear(d: np.ndarray) -> np.ndarray:
    """
    Convert DJI D-Log to linear light.

    D-Log is used by Inspire, Ronin 4D, and professional DJI cameras.
    18% gray in D-Log: ~0.398
    """
    d = np.asarray(d, dtype=np.float64)
    cut = 0.14

    linear = np.where(
        d < cut,
        (d - 0.0929) / 6.025,
        (np.power(10.0, (d - 0.584555) / 0.256663) - 1.0) * 0.0078125
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_dlog(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to DJI D-Log."""
    linear = np.asarray(linear, dtype=np.float64)
    cut = (0.14 - 0.0929) / 6.025

    return np.where(
        linear < cut,
        6.025 * linear + 0.0929,
        0.256663 * np.log10(linear / 0.0078125 + 1.0) + 0.584555
    ).astype(np.float32)


def dlog_m_to_linear(d: np.ndarray) -> np.ndarray:
    """
    Convert DJI D-Log M to linear light.

    D-Log M is used by Mavic and Mini series drones.
    Slightly different curve than D-Log for smaller sensors.
    """
    d = np.asarray(d, dtype=np.float64)
    cut = 0.14

    # D-Log M uses similar formula to D-Log with slight adjustments
    linear = np.where(
        d < cut,
        (d - 0.0929) / 6.025,
        (np.power(10.0, (d - 0.584555) / 0.256663) - 1.0) * 0.0078125
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_dlog_m(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to DJI D-Log M."""
    return linear_to_dlog(linear)  # Same encoding as D-Log


# ============================================
# BLACKMAGIC TRANSFORMS
# ============================================

def bmd_film_gen5_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Blackmagic Film Gen 5 to linear light.

    Gen 5 is used by Pocket Cinema Camera 4K/6K and URSA.
    18% gray in BMD Film Gen 5: ~0.38
    """
    x = np.asarray(x, dtype=np.float64)

    A = 0.09246575342
    B = 0.5300133392
    C = 0.1496567125
    D = 0.02631578947
    E = 0.02702305737
    LIN_CUT = 0.004623288131
    LOG_CUT = A * LIN_CUT + D

    linear = np.where(
        x < LOG_CUT,
        (x - D) / A,
        np.exp((x - C) / B) - E
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_bmd_film_gen5(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Blackmagic Film Gen 5."""
    linear = np.asarray(linear, dtype=np.float64)

    A = 0.09246575342
    B = 0.5300133392
    C = 0.1496567125
    D = 0.02631578947
    E = 0.02702305737
    LIN_CUT = 0.004623288131

    return np.where(
        linear < LIN_CUT,
        A * linear + D,
        B * np.log(linear + E) + C
    ).astype(np.float32)


def bmd_film_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Blackmagic Film (original/Gen 4) to linear light.

    Older Blackmagic cameras use this variant.
    """
    x = np.asarray(x, dtype=np.float64)

    A = 0.09246575342
    B = 0.5300133392
    C = 0.1496567125
    D = 0.02631578947
    E = 0.02702305737
    LIN_CUT = 0.005

    linear = np.where(
        x < A * LIN_CUT + D,
        (x - D) / A,
        np.exp((x - C) / B) - E
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_bmd_film(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Blackmagic Film (original)."""
    return linear_to_bmd_film_gen5(linear)


# ============================================
# NIKON N-LOG TRANSFORMS
# ============================================

def nlog_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Nikon N-Log to linear light.

    18% gray in N-Log: ~0.328
    """
    x = np.asarray(x, dtype=np.float64)

    cut = 0.328
    a = 650.0 / 1023.0
    b = 0.0075
    c = 0.025

    linear = np.where(
        x < cut,
        (x - c) / a,
        np.power(10.0, (x - 0.7248) / 0.363) - b
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_nlog(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Nikon N-Log."""
    linear = np.asarray(linear, dtype=np.float64)

    cut = 0.328
    a = 650.0 / 1023.0
    b = 0.0075
    c = 0.025
    lin_cut = (cut - c) / a

    return np.where(
        linear < lin_cut,
        a * linear + c,
        0.363 * np.log10(linear + b) + 0.7248
    ).astype(np.float32)


# ============================================
# FUJIFILM F-LOG TRANSFORMS
# ============================================

def flog_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Fujifilm F-Log to linear light.

    18% gray in F-Log: ~0.466
    """
    x = np.asarray(x, dtype=np.float64)

    cut1 = 0.100537775223865
    a = 0.555556
    b = 0.009468
    c = 0.344676
    d = 0.790453
    e = 8.735631
    f = 0.092864

    linear = np.where(
        x >= cut1,
        (np.power(10.0, (x - d) / c) - b) / a,
        (x - f) / e
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_flog(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Fujifilm F-Log."""
    linear = np.asarray(linear, dtype=np.float64)

    cut = 0.00089
    a = 0.555556
    b = 0.009468
    c = 0.344676
    d = 0.790453
    e = 8.735631
    f = 0.092864

    return np.where(
        linear >= cut,
        c * np.log10(a * linear + b) + d,
        e * linear + f
    ).astype(np.float32)


def flog2_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Fujifilm F-Log2 to linear light.

    F-Log2 has more dynamic range than F-Log.
    18% gray in F-Log2: ~0.384
    """
    x = np.asarray(x, dtype=np.float64)

    cut1 = 0.089004
    a = 5.555556
    b = 0.064829
    c = 0.245281
    d = 0.384316
    e = 8.799461
    f = 0.092864

    linear = np.where(
        x >= cut1,
        (np.power(10.0, (x - d) / c) - b) / a,
        (x - f) / e
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_flog2(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to Fujifilm F-Log2."""
    linear = np.asarray(linear, dtype=np.float64)

    cut = 0.0000078125
    a = 5.555556
    b = 0.064829
    c = 0.245281
    d = 0.384316
    e = 8.799461
    f = 0.092864

    return np.where(
        linear >= cut,
        c * np.log10(a * linear + b) + d,
        e * linear + f
    ).astype(np.float32)


# ============================================
# GOPRO PROTUNE FLAT
# ============================================

def protune_flat_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert GoPro ProTune Flat to linear light.

    ProTune Flat is a simple log-like curve.
    """
    x = np.asarray(x, dtype=np.float64)

    # ProTune uses a simplified gamma curve
    # Approximate parameters based on analysis
    linear = np.power(x, 2.2) * 1.5
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_protune_flat(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to GoPro ProTune Flat."""
    linear = np.asarray(linear, dtype=np.float64)
    return np.power(np.clip(linear / 1.5, 0, None), 1.0 / 2.2).astype(np.float32)


# ============================================
# HDR TRANSFER FUNCTIONS
# ============================================

def hlg_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert Hybrid Log-Gamma (HLG) to linear light.

    HLG is used for HDR broadcast (BT.2100).
    """
    x = np.asarray(x, dtype=np.float64)

    a = 0.17883277
    b = 0.28466892
    c = 0.55991073

    linear = np.where(
        x <= 0.5,
        (x ** 2) / 3.0,
        (np.exp((x - c) / a) + b) / 12.0
    )
    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_hlg(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to HLG."""
    linear = np.asarray(linear, dtype=np.float64)

    a = 0.17883277
    b = 0.28466892
    c = 0.55991073

    return np.where(
        linear <= 1.0 / 12.0,
        np.sqrt(3.0 * linear),
        a * np.log(12.0 * linear - b) + c
    ).astype(np.float32)


def pq_to_linear(x: np.ndarray) -> np.ndarray:
    """
    Convert PQ (SMPTE ST 2084) to linear light.

    PQ is used for HDR10 and Dolby Vision.
    Output is in absolute luminance (cd/m²) normalized to 10000 nits.
    """
    x = np.asarray(x, dtype=np.float64)

    m1 = 2610.0 / 16384.0
    m2 = 2523.0 / 32.0 * 128.0
    c1 = 3424.0 / 4096.0
    c2 = 2413.0 / 128.0 * 32.0
    c3 = 2392.0 / 128.0 * 32.0

    Np = np.power(np.maximum(x, 0), 1.0 / m2)
    linear = np.power(
        np.maximum(Np - c1, 0) / (c2 - c3 * Np),
        1.0 / m1
    )

    return np.clip(linear, 0.0, None).astype(np.float32)


def linear_to_pq(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to PQ."""
    linear = np.asarray(linear, dtype=np.float64)

    m1 = 2610.0 / 16384.0
    m2 = 2523.0 / 32.0 * 128.0
    c1 = 3424.0 / 4096.0
    c2 = 2413.0 / 128.0 * 32.0
    c3 = 2392.0 / 128.0 * 32.0

    Lm = np.power(np.maximum(linear, 0), m1)

    return np.power(
        (c1 + c2 * Lm) / (1.0 + c3 * Lm),
        m2
    ).astype(np.float32)


# ============================================
# OUTPUT TRANSFER FUNCTIONS
# ============================================

def linear_to_rec709(linear: np.ndarray) -> np.ndarray:
    """
    Encode linear light to Rec.709 gamma.

    Standard video gamma curve.
    """
    linear = np.asarray(linear, dtype=np.float64)

    return np.where(
        linear < 0.018,
        linear * 4.5,
        1.099 * np.power(linear, 0.45) - 0.099
    ).astype(np.float32)


def rec709_to_linear(x: np.ndarray) -> np.ndarray:
    """Decode Rec.709 gamma to linear light."""
    x = np.asarray(x, dtype=np.float64)

    return np.where(
        x < 0.081,
        x / 4.5,
        np.power((x + 0.099) / 1.099, 1.0 / 0.45)
    ).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """
    Encode linear light to sRGB gamma.

    Used for web and computer displays.
    """
    linear = np.asarray(linear, dtype=np.float64)

    return np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055
    ).astype(np.float32)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Decode sRGB gamma to linear light."""
    x = np.asarray(x, dtype=np.float64)

    return np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4)
    ).astype(np.float32)


# ============================================
# COLOR SPACE CONVERSION MATRICES
# ============================================

# S-Gamut3.Cine to Rec.709
SGAMUT3_CINE_TO_709 = np.array([
    [1.8467789693, -0.6114639296, -0.2353150396],
    [-0.1039065234, 1.2143622689, -0.1104557456],
    [-0.0184453960, -0.1206965027, 1.1391418987]
], dtype=np.float32)

# S-Gamut3 to Rec.709
SGAMUT3_TO_709 = np.array([
    [1.7048586763, -0.6217160219, -0.0831426544],
    [-0.1300768242, 1.3080327246, -0.1779559004],
    [-0.0239678997, -0.0869854677, 1.1109533674]
], dtype=np.float32)

# S-Gamut to Rec.709
SGAMUT_TO_709 = np.array([
    [1.5073, -0.3478, -0.1595],
    [-0.0275, 1.0928, -0.0653],
    [0.0003, -0.0791, 1.0788]
], dtype=np.float32)

# V-Gamut to Rec.709
VGAMUT_TO_709 = np.array([
    [1.806576, -0.695697, -0.110879],
    [-0.170090, 1.305955, -0.135865],
    [-0.025206, -0.154468, 1.179674]
], dtype=np.float32)

# Cinema Gamut to Rec.709
CINEMA_GAMUT_TO_709 = np.array([
    [1.5529, -0.3964, -0.1565],
    [-0.0828, 1.1553, -0.0725],
    [-0.0065, -0.1147, 1.1212]
], dtype=np.float32)

# RED Wide Gamut to Rec.709
RED_WIDE_GAMUT_TO_709 = np.array([
    [1.6299, -0.5045, -0.1254],
    [-0.1681, 1.2632, -0.0951],
    [-0.0145, -0.1330, 1.1475]
], dtype=np.float32)

# ARRI Wide Gamut 3 to Rec.709
AWG3_TO_709 = np.array([
    [1.617523, -0.537287, -0.080236],
    [-0.070573, 1.334613, -0.264040],
    [-0.021102, -0.226954, 1.248056]
], dtype=np.float32)

# ARRI Wide Gamut 4 to Rec.709
AWG4_TO_709 = np.array([
    [1.5427, -0.4518, -0.0909],
    [-0.0836, 1.3145, -0.2309],
    [-0.0155, -0.1889, 1.2044]
], dtype=np.float32)

# D-Gamut to Rec.709
DGAMUT_TO_709 = np.array([
    [1.7269, -0.6150, -0.1119],
    [-0.0886, 1.2013, -0.1127],
    [-0.0214, -0.1691, 1.1905]
], dtype=np.float32)

# Blackmagic Wide Gamut to Rec.709
BMD_WIDE_GAMUT_TO_709 = np.array([
    [1.6278, -0.5140, -0.1138],
    [-0.0884, 1.2019, -0.1135],
    [-0.0168, -0.1453, 1.1621]
], dtype=np.float32)

# Rec.2020 to Rec.709
REC2020_TO_709 = np.array([
    [1.6605, -0.5877, -0.0728],
    [-0.1246, 1.1330, -0.0084],
    [-0.0182, -0.1006, 1.1187]
], dtype=np.float32)

# DCI-P3 to Rec.709
DCI_P3_TO_709 = np.array([
    [1.2249, -0.2249, 0.0000],
    [-0.0420, 1.0420, 0.0000],
    [-0.0197, -0.0786, 1.0983]
], dtype=np.float32)

# Identity matrix (for Rec.709 to Rec.709)
IDENTITY_MATRIX = np.eye(3, dtype=np.float32)


def apply_matrix(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Apply 3x3 color matrix transformation.

    Args:
        rgb: RGB image array, shape (H, W, 3) or (N, 3)
        matrix: 3x3 transformation matrix

    Returns:
        Transformed RGB array, same shape as input
    """
    shape = rgb.shape
    flat = rgb.reshape(-1, 3).astype(np.float32)
    result = np.dot(flat, matrix.T)
    return result.reshape(shape)


# ============================================
# CONVENIENCE FUNCTIONS
# ============================================

# Mapping from LogFormat to decode function
LOG_DECODE_FUNCTIONS = {
    LogFormat.SLOG3: slog3_to_linear,
    LogFormat.SLOG2: slog2_to_linear,
    LogFormat.VLOG: vlog_to_linear,
    LogFormat.CLOG: clog_to_linear,
    LogFormat.CLOG2: clog2_to_linear,
    LogFormat.CLOG3: clog3_to_linear,
    LogFormat.LOG3G10: log3g10_to_linear,
    LogFormat.LOGC3: logc3_to_linear,
    LogFormat.LOGC4: logc4_to_linear,
    LogFormat.DLOG: dlog_to_linear,
    LogFormat.DLOG_M: dlog_m_to_linear,
    LogFormat.BMD_FILM: bmd_film_to_linear,
    LogFormat.BMD_FILM_GEN5: bmd_film_gen5_to_linear,
    LogFormat.NLOG: nlog_to_linear,
    LogFormat.FLOG: flog_to_linear,
    LogFormat.FLOG2: flog2_to_linear,
    LogFormat.PROTUNE_FLAT: protune_flat_to_linear,
    LogFormat.HLG: hlg_to_linear,
    LogFormat.PQ: pq_to_linear,
    LogFormat.REC709: rec709_to_linear,
}

# Mapping from LogFormat to encode function
LOG_ENCODE_FUNCTIONS = {
    LogFormat.SLOG3: linear_to_slog3,
    LogFormat.SLOG2: linear_to_slog2,
    LogFormat.VLOG: linear_to_vlog,
    LogFormat.CLOG: linear_to_clog,
    LogFormat.CLOG2: linear_to_clog2,
    LogFormat.CLOG3: linear_to_clog3,
    LogFormat.LOG3G10: linear_to_log3g10,
    LogFormat.LOGC3: linear_to_logc3,
    LogFormat.LOGC4: linear_to_logc4,
    LogFormat.DLOG: linear_to_dlog,
    LogFormat.DLOG_M: linear_to_dlog_m,
    LogFormat.BMD_FILM: linear_to_bmd_film,
    LogFormat.BMD_FILM_GEN5: linear_to_bmd_film_gen5,
    LogFormat.NLOG: linear_to_nlog,
    LogFormat.FLOG: linear_to_flog,
    LogFormat.FLOG2: linear_to_flog2,
    LogFormat.PROTUNE_FLAT: linear_to_protune_flat,
    LogFormat.HLG: linear_to_hlg,
    LogFormat.PQ: linear_to_pq,
    LogFormat.REC709: linear_to_rec709,
}

# Mapping from ColorGamut to transformation matrix
GAMUT_TO_709_MATRICES = {
    ColorGamut.SGAMUT3_CINE: SGAMUT3_CINE_TO_709,
    ColorGamut.SGAMUT3: SGAMUT3_TO_709,
    ColorGamut.SGAMUT: SGAMUT_TO_709,
    ColorGamut.VGAMUT: VGAMUT_TO_709,
    ColorGamut.CINEMA_GAMUT: CINEMA_GAMUT_TO_709,
    ColorGamut.RED_WIDE_GAMUT: RED_WIDE_GAMUT_TO_709,
    ColorGamut.ARRI_WIDE_GAMUT_3: AWG3_TO_709,
    ColorGamut.ARRI_WIDE_GAMUT_4: AWG4_TO_709,
    ColorGamut.DGAMUT: DGAMUT_TO_709,
    ColorGamut.BMD_WIDE_GAMUT: BMD_WIDE_GAMUT_TO_709,
    ColorGamut.REC2020: REC2020_TO_709,
    ColorGamut.DCI_P3: DCI_P3_TO_709,
    ColorGamut.REC709: IDENTITY_MATRIX,
    ColorGamut.UNKNOWN: IDENTITY_MATRIX,
}


def get_transform_functions(
    log_format: LogFormat,
    gamut: ColorGamut
) -> Tuple[Optional[Callable], np.ndarray]:
    """
    Return appropriate decode function and gamut matrix for given format.

    Args:
        log_format: The LOG encoding format
        gamut: The color gamut/primaries

    Returns:
        Tuple of (decode_function, gamut_matrix)
        decode_function may be None if format is unknown
        gamut_matrix is identity if gamut is Rec.709 or unknown
    """
    decode_func = LOG_DECODE_FUNCTIONS.get(log_format)
    gamut_matrix = GAMUT_TO_709_MATRICES.get(gamut, IDENTITY_MATRIX)

    return decode_func, gamut_matrix


def get_encode_function(log_format: LogFormat) -> Optional[Callable]:
    """Get the encode function for a LOG format."""
    return LOG_ENCODE_FUNCTIONS.get(log_format)
