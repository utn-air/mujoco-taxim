"""Rescale spatial DIGIT calibration for the batched CUDA renderer."""

import cv2
import numpy as np

from TaximSensor.Basics import sensorParams as psp


def resolution_scale(shape):
    """Validate a supported (height, width) grid and return its scale factor."""
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError("render_resolution must be (height, width)")
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in shape):
        raise ValueError("render_resolution must contain integer dimensions")
    shape = tuple(int(x) for x in shape)
    supported = {
        (psp.h, psp.w): 1,
        (psp.h // 2, psp.w // 2): 2,
        (psp.h // 4, psp.w // 4): 4,
    }
    if shape not in supported:
        raise ValueError(f"render_resolution must be one of {tuple(supported)}")
    return shape, supported[shape]


def rescale_polynomial(coefficients, scale):
    """Map native pixel polynomials onto bilinear-resize pixel centers.

    Coefficients represent a*x² + b*y² + c*x*y + d*x + e*y + f.
    A low-resolution pixel center corresponds to native index
    ``scale * index + (scale - 1) / 2`` in OpenCV's bilinear convention.
    """
    if scale == 1:
        return coefficients
    coeff = np.asarray(coefficients, dtype=np.float64)
    a, b, c, d, e, f = np.moveaxis(coeff, -1, 0)
    offset = (scale - 1) / 2
    result = np.stack(
        (
            a * scale**2,
            b * scale**2,
            c * scale**2,
            scale * (2 * a * offset + c * offset + d),
            scale * (2 * b * offset + c * offset + e),
            a * offset**2 + b * offset**2 + c * offset**2 + d * offset + e * offset + f,
        ),
        axis=-1,
    )
    return result.astype(np.float32)


def rescale_image(image, shape, *, height_units=False):
    """Bilinearly resample a native background or height map."""
    height, width = shape
    out = cv2.resize(
        np.asarray(image, dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    if height_units:
        out /= psp.h / height
    return out


def scaled_kernel_size(native_size, scale):
    """Approximate a native odd kernel's physical support on a coarser grid."""
    return max(1, 2 * round((native_size - 1) / (2 * scale)) + 1)
