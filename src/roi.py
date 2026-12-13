"""
3
Region of Interest (ROI) masking for road lane detection.

Addresses Q18: Defining a trapezoidal ROI in normalized coordinates and
understanding failure modes when vehicle pitch changes (uphill/downhill).

fns used: zeros_like - It creates a new NumPy array containing only zeros, with the same shape 
and data type as the input array (edges)
Imagine the mask as a blank black canvas.
Why create a black image?
Because we want to decide exactly which pixels should be allowed through.
At this point, no pixel is allowed.,

fillPoly(mask, vertices, 255) - 
mask	The image on which we want to draw; 
vertices	The polygon's corner coordinates;
255	The pixel intensity used to fill the polygon;
Now fillPoly() paints the inside of the trapezoid white.,

Now our mask contains two regions:
- Inside trapezoid: 255 (white).
- Outside trapezoid: 0 (black).
Important: fillPoly() modifies the existing mask array. It doesn't return a new mask that you need to assign.

cv2.bitwise_and(edges, mask) - We want to retain only the edges inside the trapezoid.
edges - - Lane boundaries.
- Road cracks.
- Vehicle boundaries.
- Trees and other background edges.

"""

import cv2
import numpy as np


def apply_roi_mask(
    edges: np.ndarray,
    top_y_ratio: float = 0.60,
    top_left_x_ratio: float = 0.45,
    top_right_x_ratio: float = 0.55,
    bottom_left_x_ratio: float = 0.10,
    bottom_right_x_ratio: float = 0.95,
) -> np.ndarray:
    """
    Mask out everything outside a trapezoidal road ROI.

    Normalized ratios make the ROI resolution-independent.
    """
    h, w = edges.shape[:2]
    vertices = np.array(
        [
            [
                (int(w * bottom_left_x_ratio), h),
                (int(w * top_left_x_ratio), int(h * top_y_ratio)),
                (int(w * top_right_x_ratio), int(h * top_y_ratio)),
                (int(w * bottom_right_x_ratio), h),
            ]
        ],
        dtype=np.int32,
    )

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(edges, mask)
