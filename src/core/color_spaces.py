"""
Color Space Conversions and Utilities

Provides conversions between various color spaces:
- RGB <-> HSV/HSL
- RGB <-> YCbCr (BT.601, BT.709, BT.2020)
- RGB <-> LAB
- RGB <-> XYZ
- Chromatic adaptation (D50 <-> D65)
"""

import numpy as np
from typing import Tuple


# ============================================
# RGB <-> HSV CONVERSIONS
# ============================================

def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB to HSV color space.

    Args:
        rgb: RGB image, shape (H, W, 3), range 0-1

    Returns:
        HSV image, shape (H, W, 3)
        H: 0-360, S: 0-1, V: 0-1
    """
    rgb = np.asarray(rgb, dtype=np.float32)

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    v = np.maximum(np.maximum(r, g), b)
    c = v - np.minimum(np.minimum(r, g), b)

    # Saturation
    s = np.where(v != 0, c / v, 0)

    # Hue
    h = np.zeros_like(v)

    # When max is R
    mask = (v == r) & (c != 0)
    h[mask] = 60 * (((g[mask] - b[mask]) / c[mask]) % 6)

    # When max is G
    mask = (v == g) & (c != 0)
    h[mask] = 60 * ((b[mask] - r[mask]) / c[mask] + 2)

    # When max is B
    mask = (v == b) & (c != 0)
    h[mask] = 60 * ((r[mask] - g[mask]) / c[mask] + 4)

    return np.stack([h, s, v], axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """
    Convert HSV to RGB color space.

    Args:
        hsv: HSV image, shape (H, W, 3)
             H: 0-360, S: 0-1, V: 0-1

    Returns:
        RGB image, shape (H, W, 3), range 0-1
    """
    hsv = np.asarray(hsv, dtype=np.float32)

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    c = v * s
    h_prime = h / 60
    x = c * (1 - np.abs(h_prime % 2 - 1))

    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)

    # 0 <= h < 60
    mask = (h_prime >= 0) & (h_prime < 1)
    r[mask], g[mask], b[mask] = c[mask], x[mask], 0

    # 60 <= h < 120
    mask = (h_prime >= 1) & (h_prime < 2)
    r[mask], g[mask], b[mask] = x[mask], c[mask], 0

    # 120 <= h < 180
    mask = (h_prime >= 2) & (h_prime < 3)
    r[mask], g[mask], b[mask] = 0, c[mask], x[mask]

    # 180 <= h < 240
    mask = (h_prime >= 3) & (h_prime < 4)
    r[mask], g[mask], b[mask] = 0, x[mask], c[mask]

    # 240 <= h < 300
    mask = (h_prime >= 4) & (h_prime < 5)
    r[mask], g[mask], b[mask] = x[mask], 0, c[mask]

    # 300 <= h < 360
    mask = (h_prime >= 5) & (h_prime < 6)
    r[mask], g[mask], b[mask] = c[mask], 0, x[mask]

    m = v - c

    return np.stack([r + m, g + m, b + m], axis=-1)


def rgb_to_hsl(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB to HSL color space.

    Args:
        rgb: RGB image, shape (H, W, 3), range 0-1

    Returns:
        HSL image, shape (H, W, 3)
        H: 0-360, S: 0-1, L: 0-1
    """
    rgb = np.asarray(rgb, dtype=np.float32)

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    c = max_c - min_c

    # Lightness
    l = (max_c + min_c) / 2

    # Saturation
    s = np.where(c != 0, c / (1 - np.abs(2 * l - 1)), 0)

    # Hue (same as HSV)
    h = np.zeros_like(l)

    mask = (max_c == r) & (c != 0)
    h[mask] = 60 * (((g[mask] - b[mask]) / c[mask]) % 6)

    mask = (max_c == g) & (c != 0)
    h[mask] = 60 * ((b[mask] - r[mask]) / c[mask] + 2)

    mask = (max_c == b) & (c != 0)
    h[mask] = 60 * ((r[mask] - g[mask]) / c[mask] + 4)

    return np.stack([h, s, l], axis=-1)


def hsl_to_rgb(hsl: np.ndarray) -> np.ndarray:
    """
    Convert HSL to RGB color space.

    Args:
        hsl: HSL image, shape (H, W, 3)
             H: 0-360, S: 0-1, L: 0-1

    Returns:
        RGB image, shape (H, W, 3), range 0-1
    """
    hsl = np.asarray(hsl, dtype=np.float32)

    h, s, l = hsl[:, :, 0], hsl[:, :, 1], hsl[:, :, 2]

    c = (1 - np.abs(2 * l - 1)) * s
    h_prime = h / 60
    x = c * (1 - np.abs(h_prime % 2 - 1))

    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)

    mask = (h_prime >= 0) & (h_prime < 1)
    r[mask], g[mask], b[mask] = c[mask], x[mask], 0

    mask = (h_prime >= 1) & (h_prime < 2)
    r[mask], g[mask], b[mask] = x[mask], c[mask], 0

    mask = (h_prime >= 2) & (h_prime < 3)
    r[mask], g[mask], b[mask] = 0, c[mask], x[mask]

    mask = (h_prime >= 3) & (h_prime < 4)
    r[mask], g[mask], b[mask] = 0, x[mask], c[mask]

    mask = (h_prime >= 4) & (h_prime < 5)
    r[mask], g[mask], b[mask] = x[mask], 0, c[mask]

    mask = (h_prime >= 5) & (h_prime < 6)
    r[mask], g[mask], b[mask] = c[mask], 0, x[mask]

    m = l - c / 2

    return np.stack([r + m, g + m, b + m], axis=-1)


# ============================================
# RGB <-> YCbCr CONVERSIONS
# ============================================

# BT.709 coefficients (HD video)
BT709_KR = 0.2126
BT709_KG = 0.7152
BT709_KB = 0.0722

# BT.601 coefficients (SD video)
BT601_KR = 0.299
BT601_KG = 0.587
BT601_KB = 0.114

# BT.2020 coefficients (UHD/HDR)
BT2020_KR = 0.2627
BT2020_KG = 0.6780
BT2020_KB = 0.0593


def rgb_to_ycbcr(rgb: np.ndarray, standard: str = "bt709") -> np.ndarray:
    """
    Convert RGB to YCbCr color space.

    Args:
        rgb: RGB image, shape (H, W, 3), range 0-1
        standard: "bt709", "bt601", or "bt2020"

    Returns:
        YCbCr image, shape (H, W, 3)
        Y: 0-1, Cb: -0.5 to 0.5, Cr: -0.5 to 0.5
    """
    rgb = np.asarray(rgb, dtype=np.float32)

    if standard == "bt709":
        kr, kg, kb = BT709_KR, BT709_KG, BT709_KB
    elif standard == "bt601":
        kr, kg, kb = BT601_KR, BT601_KG, BT601_KB
    elif standard == "bt2020":
        kr, kg, kb = BT2020_KR, BT2020_KG, BT2020_KB
    else:
        raise ValueError(f"Unknown standard: {standard}")

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    y = kr * r + kg * g + kb * b
    cb = (b - y) / (2 * (1 - kb))
    cr = (r - y) / (2 * (1 - kr))

    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycbcr: np.ndarray, standard: str = "bt709") -> np.ndarray:
    """
    Convert YCbCr to RGB color space.

    Args:
        ycbcr: YCbCr image, shape (H, W, 3)
        standard: "bt709", "bt601", or "bt2020"

    Returns:
        RGB image, shape (H, W, 3), range 0-1
    """
    ycbcr = np.asarray(ycbcr, dtype=np.float32)

    if standard == "bt709":
        kr, kg, kb = BT709_KR, BT709_KG, BT709_KB
    elif standard == "bt601":
        kr, kg, kb = BT601_KR, BT601_KG, BT601_KB
    elif standard == "bt2020":
        kr, kg, kb = BT2020_KR, BT2020_KG, BT2020_KB
    else:
        raise ValueError(f"Unknown standard: {standard}")

    y, cb, cr = ycbcr[:, :, 0], ycbcr[:, :, 1], ycbcr[:, :, 2]

    r = y + 2 * (1 - kr) * cr
    g = y - (2 * kb * (1 - kb) / kg) * cb - (2 * kr * (1 - kr) / kg) * cr
    b = y + 2 * (1 - kb) * cb

    return np.stack([r, g, b], axis=-1)


def get_luminance(rgb: np.ndarray, standard: str = "bt709") -> np.ndarray:
    """
    Calculate luminance from RGB.

    Args:
        rgb: RGB image, shape (H, W, 3), range 0-1
        standard: "bt709", "bt601", or "bt2020"

    Returns:
        Luminance array, shape (H, W)
    """
    rgb = np.asarray(rgb, dtype=np.float32)

    if standard == "bt709":
        kr, kg, kb = BT709_KR, BT709_KG, BT709_KB
    elif standard == "bt601":
        kr, kg, kb = BT601_KR, BT601_KG, BT601_KB
    elif standard == "bt2020":
        kr, kg, kb = BT2020_KR, BT2020_KG, BT2020_KB
    else:
        raise ValueError(f"Unknown standard: {standard}")

    return kr * rgb[:, :, 0] + kg * rgb[:, :, 1] + kb * rgb[:, :, 2]


# ============================================
# RGB <-> XYZ <-> LAB CONVERSIONS
# ============================================

# D65 white point
D65_X = 0.95047
D65_Y = 1.00000
D65_Z = 1.08883

# D50 white point
D50_X = 0.96422
D50_Y = 1.00000
D50_Z = 0.82521

# sRGB to XYZ matrix (D65)
SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041]
], dtype=np.float32)

# XYZ to sRGB matrix (D65)
XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252]
], dtype=np.float32)


def rgb_to_xyz(rgb: np.ndarray) -> np.ndarray:
    """
    Convert linear RGB to CIE XYZ.

    Args:
        rgb: Linear RGB image, shape (H, W, 3), range 0-1

    Returns:
        XYZ image, shape (H, W, 3)
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    shape = rgb.shape
    flat = rgb.reshape(-1, 3)
    xyz = np.dot(flat, SRGB_TO_XYZ.T)
    return xyz.reshape(shape)


def xyz_to_rgb(xyz: np.ndarray) -> np.ndarray:
    """
    Convert CIE XYZ to linear RGB.

    Args:
        xyz: XYZ image, shape (H, W, 3)

    Returns:
        Linear RGB image, shape (H, W, 3)
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    shape = xyz.shape
    flat = xyz.reshape(-1, 3)
    rgb = np.dot(flat, XYZ_TO_SRGB.T)
    return np.clip(rgb.reshape(shape), 0, None)


def xyz_to_lab(xyz: np.ndarray, white_point: str = "D65") -> np.ndarray:
    """
    Convert CIE XYZ to CIELAB.

    Args:
        xyz: XYZ image, shape (H, W, 3)
        white_point: "D65" or "D50"

    Returns:
        LAB image, shape (H, W, 3)
        L: 0-100, a: -128 to 127, b: -128 to 127
    """
    xyz = np.asarray(xyz, dtype=np.float32)

    if white_point == "D65":
        xn, yn, zn = D65_X, D65_Y, D65_Z
    elif white_point == "D50":
        xn, yn, zn = D50_X, D50_Y, D50_Z
    else:
        raise ValueError(f"Unknown white point: {white_point}")

    # Normalize by white point
    x = xyz[:, :, 0] / xn
    y = xyz[:, :, 1] / yn
    z = xyz[:, :, 2] / zn

    # Apply f function
    delta = 6 / 29
    delta_cube = delta ** 3

    def f(t):
        return np.where(t > delta_cube, np.cbrt(t), t / (3 * delta ** 2) + 4 / 29)

    fx = f(x)
    fy = f(y)
    fz = f(z)

    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)

    return np.stack([L, a, b], axis=-1)


def lab_to_xyz(lab: np.ndarray, white_point: str = "D65") -> np.ndarray:
    """
    Convert CIELAB to CIE XYZ.

    Args:
        lab: LAB image, shape (H, W, 3)
        white_point: "D65" or "D50"

    Returns:
        XYZ image, shape (H, W, 3)
    """
    lab = np.asarray(lab, dtype=np.float32)

    if white_point == "D65":
        xn, yn, zn = D65_X, D65_Y, D65_Z
    elif white_point == "D50":
        xn, yn, zn = D50_X, D50_Y, D50_Z
    else:
        raise ValueError(f"Unknown white point: {white_point}")

    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    fy = (L + 16) / 116
    fx = a / 500 + fy
    fz = fy - b / 200

    delta = 6 / 29

    def f_inv(t):
        return np.where(t > delta, t ** 3, 3 * delta ** 2 * (t - 4 / 29))

    x = xn * f_inv(fx)
    y = yn * f_inv(fy)
    z = zn * f_inv(fz)

    return np.stack([x, y, z], axis=-1)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    Convert linear RGB to CIELAB.

    Args:
        rgb: Linear RGB image, shape (H, W, 3), range 0-1

    Returns:
        LAB image, shape (H, W, 3)
    """
    xyz = rgb_to_xyz(rgb)
    return xyz_to_lab(xyz)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """
    Convert CIELAB to linear RGB.

    Args:
        lab: LAB image, shape (H, W, 3)

    Returns:
        Linear RGB image, shape (H, W, 3)
    """
    xyz = lab_to_xyz(lab)
    return xyz_to_rgb(xyz)


# ============================================
# CHROMATIC ADAPTATION
# ============================================

# Bradford chromatic adaptation matrices
BRADFORD_D65_TO_D50 = np.array([
    [1.0478112, 0.0228866, -0.0501270],
    [0.0295424, 0.9904844, -0.0170491],
    [-0.0092345, 0.0150436, 0.7521316]
], dtype=np.float32)

BRADFORD_D50_TO_D65 = np.array([
    [0.9555766, -0.0230393, 0.0631636],
    [-0.0282895, 1.0099416, 0.0210077],
    [0.0122982, -0.0204830, 1.3299098]
], dtype=np.float32)


def adapt_d65_to_d50(xyz: np.ndarray) -> np.ndarray:
    """
    Chromatic adaptation from D65 to D50 illuminant.

    Args:
        xyz: XYZ image (D65)

    Returns:
        XYZ image (D50)
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    shape = xyz.shape
    flat = xyz.reshape(-1, 3)
    adapted = np.dot(flat, BRADFORD_D65_TO_D50.T)
    return adapted.reshape(shape)


def adapt_d50_to_d65(xyz: np.ndarray) -> np.ndarray:
    """
    Chromatic adaptation from D50 to D65 illuminant.

    Args:
        xyz: XYZ image (D50)

    Returns:
        XYZ image (D65)
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    shape = xyz.shape
    flat = xyz.reshape(-1, 3)
    adapted = np.dot(flat, BRADFORD_D50_TO_D65.T)
    return adapted.reshape(shape)


# ============================================
# COLOR TEMPERATURE UTILITIES
# ============================================

def kelvin_to_rgb(kelvin: float) -> Tuple[float, float, float]:
    """
    Convert color temperature in Kelvin to RGB multipliers.

    Based on approximation by Tanner Helland.

    Args:
        kelvin: Color temperature (1000-40000K)

    Returns:
        Tuple of (R, G, B) multipliers normalized to max = 1
    """
    temp = kelvin / 100.0

    # Red
    if temp <= 66:
        r = 255
    else:
        r = temp - 60
        r = 329.698727446 * (r ** -0.1332047592)
        r = max(0, min(255, r))

    # Green
    if temp <= 66:
        g = temp
        g = 99.4708025861 * np.log(g) - 161.1195681661
        g = max(0, min(255, g))
    else:
        g = temp - 60
        g = 288.1221695283 * (g ** -0.0755148492)
        g = max(0, min(255, g))

    # Blue
    if temp >= 66:
        b = 255
    elif temp <= 19:
        b = 0
    else:
        b = temp - 10
        b = 138.5177312231 * np.log(b) - 305.0447927307
        b = max(0, min(255, b))

    # Normalize so max is 1.0
    max_val = max(r, g, b)
    return (r / max_val, g / max_val, b / max_val)


def rgb_to_kelvin_approx(r: float, g: float, b: float) -> int:
    """
    Approximate color temperature from RGB values.

    This is a rough estimation based on R/B ratio.

    Args:
        r, g, b: RGB values (0-1)

    Returns:
        Estimated color temperature in Kelvin
    """
    if b <= 0:
        return 10000

    ratio = r / b

    if ratio > 1.5:
        # Very warm
        return int(2000 + (ratio - 1.5) * 500)
    elif ratio > 1.0:
        # Warm
        return int(3500 + (ratio - 1.0) * 3000)
    elif ratio > 0.7:
        # Neutral
        return int(5500 + (1.0 - ratio) * 3000)
    else:
        # Cool
        return int(8000 + (0.7 - ratio) * 5000)
