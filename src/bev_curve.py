"""
Bird's-Eye View (BEV) perspective transform and 2nd-order polynomial lane fitting.

Addresses Q20: Adapting straight-line Hough fitting to sharp curved lanes using
inverse perspective mapping (IPM), sliding-window pixel search, and x = Ay^2 + By + C.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


def get_bev_matrices(width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute perspective transform M (road -> BEV) and inverse M_inv (BEV -> road)."""
    src = np.float32(
        [
            [width * 0.43, height * 0.63],
            [width * 0.57, height * 0.63],
            [width * 0.90, height * 0.98],
            [width * 0.10, height * 0.98],
        ]
    )
    dst = np.float32(
        [
            [width * 0.25, 0],
            [width * 0.75, 0],
            [width * 0.75, height],
            [width * 0.25, height],
        ]
    )
    m = cv2.getPerspectiveTransform(src, dst)
    m_inv = cv2.getPerspectiveTransform(dst, src)
    return m, m_inv


def warp_to_bev(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Warp an image or binary mask into Bird's-Eye View."""
    h, w = image.shape[:2]
    m, m_inv = get_bev_matrices(w, h)
    bev = cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_LINEAR)
    return bev, m_inv


def fit_polynomial_lanes(
    bev_mask: np.ndarray,
    n_windows: int = 9,
    margin: int = 80,
    minpix: int = 40,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Fit 2nd-order polynomials x = Ay^2 + By + C to left and right lanes in BEV.
    """
    h, w = bev_mask.shape[:2]
    histogram = np.sum(bev_mask[h // 2 :, :], axis=0)
    midpoint = w // 2
    leftx_base = int(np.argmax(histogram[:midpoint]))
    rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

    window_height = h // n_windows
    nonzero = bev_mask.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_inds = []
    right_lane_inds = []

    for window in range(n_windows):
        win_y_low = h - (window + 1) * window_height
        win_y_high = h - window * window_height

        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xleft_low)
            & (nonzerox < win_xleft_high)
        ).nonzero()[0]
        good_right = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xright_low)
            & (nonzerox < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left)
        right_lane_inds.append(good_right)

        if len(good_left) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left]))
        if len(good_right) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right]))

    left_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=int)
    right_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=int)

    left_fit = (
        np.polyfit(nonzeroy[left_inds], nonzerox[left_inds], 2)
        if len(left_inds) > 50
        else None
    )
    right_fit = (
        np.polyfit(nonzeroy[right_inds], nonzerox[right_inds], 2)
        if len(right_inds) > 50
        else None
    )
    return left_fit, right_fit
