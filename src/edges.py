"""
2
Gaussian smoothing and Canny edge detection.

Addresses:
- Q14: Why Gaussian blur precedes Canny and how kernel size is chosen.
- Q15: Canny internals (Sobel gradients, Non-Maximum Suppression, Hysteresis).

Fns used: cv2.cvtColor - COLOR_BGR2GRAY, GaussianBlur, Canny
"""

import cv2
import numpy as np


def detect_edges(
    image: np.ndarray,
    kernel_size: int = 5,
    low_threshold: int = 50,
    high_threshold: int = 150,
) -> np.ndarray:
    """
    Apply Gaussian blur followed by Canny edge detection.

    Args:
        image: Grayscale or single-channel mask image (uint8).
        kernel_size: Odd integer for Gaussian kernel (e.g., 3, 5, 7).
                     5x5 is a good balance for 540p-720p road video: suppresses
                     asphalt grain/salt-and-pepper noise without blurring away
                     thin lane edges.
        low_threshold: Lower hysteresis threshold.
        high_threshold: Upper hysteresis threshold (typically 2x-3x low_threshold).

    Returns:
        Binary edge map (uint8, 0 or 255).
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    edges = cv2.Canny(blurred, low_threshold, high_threshold)
    return edges
