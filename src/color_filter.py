"""
1
Color space filtering for isolating white and yellow lane markings.

Addresses Q23: Why HLS/HSV/LAB/YUV outperform raw grayscale under harsh sunlight,
shadows, and varying road surfaces.

Packages: cv2, numpy
Fns used: cvtcolor, cv2.inRange() produces a binary image, cv2.bitwise_or, 

cv2.bitwise_and - The second bgr_frame is not another image we want to mix with the first one. We pass the same image 
twice because bitwise_and needs two source inputs, and the separate mask argument controls which locations are processed.

Suppose you're building a system that compares two images of the same road:
- src1: Image captured by Camera 1.
- src2: Image captured by Camera 2.
- mask: A region-selection mask that tells OpenCV which parts of the images we want to compare.

In our lane detection project, we don't need two different camera images.
We want to preserve the original road image wherever our color mask detects white or yellow lane markings.
"""

import cv2
import numpy as np


def isolate_lane_colors(bgr_frame: np.ndarray) -> np.ndarray:
    """
    Isolate white and yellow lane markings using the HLS color space.

    Why HLS?
    - L (Lightness) separates brightness from color, making white lines easy to
      threshold even when road asphalt varies in shade.
    - S (Saturation) stays high for yellow lines regardless of harsh sunlight
      or shadows, unlike grayscale where yellow can blend into bright asphalt.

    Returns:
        Binary mask (uint8, 0 or 255) of candidate lane pixels.
    """
    hls = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HLS)

    # White mask: high Lightness (L)
    lower_white = np.array([0, 200, 0], dtype=np.uint8)
    upper_white = np.array([180, 255, 255], dtype=np.uint8)
    white_mask = cv2.inRange(hls, lower_white, upper_white)

    # Yellow mask: Hue in [15, 35] (OpenCV H is 0..179), moderate-to-high Saturation
    lower_yellow = np.array([15, 30, 115], dtype=np.uint8)
    upper_yellow = np.array([35, 204, 255], dtype=np.uint8)
    yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)

    combined_mask = cv2.bitwise_or(white_mask, yellow_mask)
    return combined_mask


def apply_color_mask(bgr_frame: np.ndarray) -> np.ndarray:
    """Keep only pixels that match the white/yellow lane color mask."""
    mask = isolate_lane_colors(bgr_frame)
    return cv2.bitwise_and(bgr_frame, bgr_frame, mask=mask)