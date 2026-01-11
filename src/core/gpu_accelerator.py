"""
GPU Acceleration Module

Provides GPU-accelerated versions of color processing operations
using CuPy (CUDA) when available.

Falls back to NumPy CPU implementations when GPU is not available.
"""

from typing import Optional, Callable, Any
import numpy as np

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


class GPUAccelerator:
    """
    GPU acceleration manager.

    Handles device selection, memory management, and provides
    GPU-accelerated implementations of common operations.
    """

    def __init__(self, device_id: int = 0, enabled: bool = True):
        """
        Initialize GPU accelerator.

        Args:
            device_id: CUDA device ID to use
            enabled: Whether to enable GPU acceleration
        """
        self.device_id = device_id
        self._enabled = enabled and CUPY_AVAILABLE
        self._device_info: Optional[dict] = None

        if self._enabled:
            self._init_device()

    def _init_device(self):
        """Initialize CUDA device and get info."""
        if not CUPY_AVAILABLE:
            self._enabled = False
            return

        try:
            cp.cuda.Device(self.device_id).use()
            device = cp.cuda.Device(self.device_id)

            self._device_info = {
                'name': device.name.decode() if hasattr(device, 'name') else 'Unknown',
                'compute_capability': device.compute_capability,
                'total_memory': device.mem_info[1],
                'free_memory': device.mem_info[0],
            }
        except Exception as e:
            print(f"Failed to initialize GPU: {e}")
            self._enabled = False

    @property
    def is_available(self) -> bool:
        """Check if GPU acceleration is available and enabled."""
        return self._enabled

    @property
    def device_info(self) -> Optional[dict]:
        """Get GPU device information."""
        return self._device_info

    def to_gpu(self, array: np.ndarray) -> Any:
        """
        Transfer NumPy array to GPU.

        Args:
            array: NumPy array

        Returns:
            CuPy array if GPU available, otherwise NumPy array
        """
        if self._enabled:
            return cp.asarray(array)
        return array

    def to_cpu(self, array: Any) -> np.ndarray:
        """
        Transfer array from GPU to CPU.

        Args:
            array: CuPy or NumPy array

        Returns:
            NumPy array
        """
        if self._enabled and hasattr(array, 'get'):
            return array.get()
        return np.asarray(array)

    def get_array_module(self, array: Any):
        """
        Get the appropriate array module (numpy or cupy) for the array.

        Args:
            array: Input array

        Returns:
            numpy or cupy module
        """
        if self._enabled and hasattr(array, 'device'):
            return cp
        return np

    def synchronize(self):
        """Synchronize GPU operations (wait for completion)."""
        if self._enabled:
            cp.cuda.Stream.null.synchronize()

    def clear_memory(self):
        """Clear GPU memory cache."""
        if self._enabled:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()


# Global GPU accelerator instance
_gpu_accelerator: Optional[GPUAccelerator] = None


def get_accelerator() -> GPUAccelerator:
    """Get or create the global GPU accelerator instance."""
    global _gpu_accelerator
    if _gpu_accelerator is None:
        _gpu_accelerator = GPUAccelerator()
    return _gpu_accelerator


def gpu_enabled() -> bool:
    """Check if GPU acceleration is available."""
    return get_accelerator().is_available


# ============================================
# GPU-ACCELERATED OPERATIONS
# ============================================

def apply_matrix_gpu(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Apply 3x3 color matrix transformation (GPU accelerated).

    Args:
        rgb: RGB image, shape (H, W, 3)
        matrix: 3x3 transformation matrix

    Returns:
        Transformed image
    """
    accel = get_accelerator()

    if accel.is_available:
        rgb_gpu = accel.to_gpu(rgb.astype(np.float32))
        matrix_gpu = accel.to_gpu(matrix.astype(np.float32))

        shape = rgb_gpu.shape
        flat = rgb_gpu.reshape(-1, 3)
        result = cp.dot(flat, matrix_gpu.T)

        return accel.to_cpu(result.reshape(shape))
    else:
        shape = rgb.shape
        flat = rgb.reshape(-1, 3).astype(np.float32)
        result = np.dot(flat, matrix.T)
        return result.reshape(shape)


def apply_lut_gpu(
    frame: np.ndarray,
    lut_data: np.ndarray,
    lut_size: int
) -> np.ndarray:
    """
    Apply 3D LUT using trilinear interpolation (GPU accelerated).

    Args:
        frame: RGB image, shape (H, W, 3), range 0-1
        lut_data: LUT data, shape (size, size, size, 3)
        lut_size: LUT resolution

    Returns:
        Color-transformed frame
    """
    accel = get_accelerator()

    if accel.is_available:
        frame_gpu = accel.to_gpu(np.clip(frame, 0, 1).astype(np.float32))
        lut_gpu = accel.to_gpu(lut_data.astype(np.float32))

        # Scale to LUT indices
        r = frame_gpu[:, :, 0] * (lut_size - 1)
        g = frame_gpu[:, :, 1] * (lut_size - 1)
        b = frame_gpu[:, :, 2] * (lut_size - 1)

        # Integer indices
        r0 = cp.clip(cp.floor(r).astype(cp.int32), 0, lut_size - 2)
        g0 = cp.clip(cp.floor(g).astype(cp.int32), 0, lut_size - 2)
        b0 = cp.clip(cp.floor(b).astype(cp.int32), 0, lut_size - 2)

        r1 = r0 + 1
        g1 = g0 + 1
        b1 = b0 + 1

        # Fractional parts
        dr = (r - r0)[:, :, cp.newaxis]
        dg = (g - g0)[:, :, cp.newaxis]
        db = (b - b0)[:, :, cp.newaxis]

        # Get 8 corners
        c000 = lut_gpu[r0, g0, b0]
        c001 = lut_gpu[r0, g0, b1]
        c010 = lut_gpu[r0, g1, b0]
        c011 = lut_gpu[r0, g1, b1]
        c100 = lut_gpu[r1, g0, b0]
        c101 = lut_gpu[r1, g0, b1]
        c110 = lut_gpu[r1, g1, b0]
        c111 = lut_gpu[r1, g1, b1]

        # Trilinear interpolation
        c00 = c000 * (1 - dr) + c100 * dr
        c01 = c001 * (1 - dr) + c101 * dr
        c10 = c010 * (1 - dr) + c110 * dr
        c11 = c011 * (1 - dr) + c111 * dr

        c0 = c00 * (1 - dg) + c10 * dg
        c1 = c01 * (1 - dg) + c11 * dg

        result = c0 * (1 - db) + c1 * db

        return accel.to_cpu(cp.clip(result, 0, 1))

    else:
        # Fall back to CPU implementation
        from .lut_engine import LUT3D, apply_lut_trilinear
        lut = LUT3D(
            data=lut_data,
            size=lut_size,
            title="",
            domain_min=(0, 0, 0),
            domain_max=(1, 1, 1)
        )
        return apply_lut_trilinear(frame, lut)


def apply_gain_gpu(frame: np.ndarray, gain: float) -> np.ndarray:
    """
    Apply gain (exposure) adjustment (GPU accelerated).

    Args:
        frame: RGB image
        gain: Multiplier

    Returns:
        Adjusted image
    """
    accel = get_accelerator()

    if accel.is_available:
        frame_gpu = accel.to_gpu(frame.astype(np.float32))
        result = frame_gpu * gain
        return accel.to_cpu(cp.clip(result, 0, 1))
    else:
        return np.clip(frame * gain, 0, 1).astype(np.float32)


def apply_lift_gain_gamma_gpu(
    frame: np.ndarray,
    lift: float = 0.0,
    gain: float = 1.0,
    gamma: float = 1.0
) -> np.ndarray:
    """
    Apply lift/gain/gamma color correction (GPU accelerated).

    Formula: output = (input * gain + lift) ^ gamma

    Args:
        frame: RGB image
        lift: Black level offset
        gain: Multiplier
        gamma: Power curve (1.0 = linear)

    Returns:
        Corrected image
    """
    accel = get_accelerator()

    if accel.is_available:
        frame_gpu = accel.to_gpu(frame.astype(np.float32))
        result = frame_gpu * gain + lift

        if gamma != 1.0:
            result = cp.power(cp.maximum(result, 0), gamma)

        return accel.to_cpu(cp.clip(result, 0, 1))
    else:
        result = frame * gain + lift
        if gamma != 1.0:
            result = np.power(np.maximum(result, 0), gamma)
        return np.clip(result, 0, 1).astype(np.float32)


def apply_saturation_gpu(frame: np.ndarray, saturation: float) -> np.ndarray:
    """
    Apply saturation adjustment (GPU accelerated).

    Args:
        frame: RGB image, shape (H, W, 3)
        saturation: Saturation multiplier (1.0 = no change)

    Returns:
        Adjusted image
    """
    accel = get_accelerator()

    if accel.is_available:
        frame_gpu = accel.to_gpu(frame.astype(np.float32))

        # Calculate luminance (BT.709)
        luma = (
            0.2126 * frame_gpu[:, :, 0] +
            0.7152 * frame_gpu[:, :, 1] +
            0.0722 * frame_gpu[:, :, 2]
        )

        # Interpolate between grayscale and original
        luma_3ch = cp.stack([luma, luma, luma], axis=-1)
        result = luma_3ch + saturation * (frame_gpu - luma_3ch)

        return accel.to_cpu(cp.clip(result, 0, 1))
    else:
        # Calculate luminance
        luma = (
            0.2126 * frame[:, :, 0] +
            0.7152 * frame[:, :, 1] +
            0.0722 * frame[:, :, 2]
        )
        luma_3ch = np.stack([luma, luma, luma], axis=-1)
        result = luma_3ch + saturation * (frame - luma_3ch)
        return np.clip(result, 0, 1).astype(np.float32)


def histogram_gpu(frame: np.ndarray, bins: int = 256) -> np.ndarray:
    """
    Calculate histogram (GPU accelerated).

    Args:
        frame: Image array
        bins: Number of histogram bins

    Returns:
        Histogram array
    """
    accel = get_accelerator()

    if accel.is_available:
        frame_gpu = accel.to_gpu(frame.flatten().astype(np.float32))
        hist, _ = cp.histogram(frame_gpu, bins=bins, range=(0, 1))
        return accel.to_cpu(hist)
    else:
        hist, _ = np.histogram(frame.flatten(), bins=bins, range=(0, 1))
        return hist


def gaussian_blur_gpu(
    frame: np.ndarray,
    sigma: float
) -> np.ndarray:
    """
    Apply Gaussian blur (GPU accelerated).

    Uses separable convolution for efficiency.

    Args:
        frame: Image array
        sigma: Gaussian sigma

    Returns:
        Blurred image
    """
    accel = get_accelerator()

    # Create Gaussian kernel
    kernel_size = int(sigma * 6) | 1  # Odd number
    x = np.arange(kernel_size) - kernel_size // 2
    kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()

    if accel.is_available:
        frame_gpu = accel.to_gpu(frame.astype(np.float32))
        kernel_gpu = accel.to_gpu(kernel.astype(np.float32))

        # Separable convolution (horizontal then vertical)
        from cupyx.scipy import ndimage
        result = ndimage.convolve1d(frame_gpu, kernel_gpu, axis=1)
        result = ndimage.convolve1d(result, kernel_gpu, axis=0)

        return accel.to_cpu(result)
    else:
        from scipy import ndimage
        result = ndimage.convolve1d(frame, kernel, axis=1)
        result = ndimage.convolve1d(result, kernel, axis=0)
        return result.astype(np.float32)


def batch_process_gpu(
    frames: list,
    process_func: Callable,
    batch_size: int = 4
) -> list:
    """
    Process multiple frames in batches on GPU.

    Args:
        frames: List of frame arrays
        process_func: Function to apply to each frame
        batch_size: Number of frames to process simultaneously

    Returns:
        List of processed frames
    """
    accel = get_accelerator()
    results = []

    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]

        if accel.is_available:
            # Stack batch for parallel processing
            batch_gpu = [accel.to_gpu(f.astype(np.float32)) for f in batch]
            processed = [process_func(f) for f in batch_gpu]
            results.extend([accel.to_cpu(p) for p in processed])
        else:
            results.extend([process_func(f) for f in batch])

    return results


# ============================================
# CONVENIENCE FUNCTIONS
# ============================================

def process_frame_gpu(
    frame: np.ndarray,
    operations: list
) -> np.ndarray:
    """
    Apply a sequence of operations to a frame on GPU.

    Args:
        frame: Input frame
        operations: List of (function, kwargs) tuples

    Returns:
        Processed frame
    """
    accel = get_accelerator()

    if accel.is_available:
        result = accel.to_gpu(frame.astype(np.float32))
        for op_func, kwargs in operations:
            # Convert any numpy arrays in kwargs to cupy
            gpu_kwargs = {}
            for k, v in kwargs.items():
                if isinstance(v, np.ndarray):
                    gpu_kwargs[k] = accel.to_gpu(v)
                else:
                    gpu_kwargs[k] = v
            result = op_func(result, **gpu_kwargs)
        return accel.to_cpu(cp.clip(result, 0, 1))
    else:
        result = frame.astype(np.float32)
        for op_func, kwargs in operations:
            result = op_func(result, **kwargs)
        return np.clip(result, 0, 1).astype(np.float32)
