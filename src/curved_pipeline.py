"""
Curved-Lane Detection pipeline: identical to `src/pipeline.py`, but swaps
Hough Transform (`detect_hough_segments` + `fit_lane_lines`) for Bird's-Eye View
(`warp_to_bev` + `fit_polynomial_lanes`).
"""

import time
from typing import Optional, Tuple
import cv2
import numpy as np

from src.color_filter import isolate_lane_colors
from src.edges import detect_edges
from src.roi import apply_roi_mask
from src.bev_curve import warp_to_bev, fit_polynomial_from_prior

YM_PER_PIX = 30.0 / 720.0
XM_PER_PIX = 3.7 / 700.0


class PolySmoother:
    """EMA smoother for 2nd-order polynomial coefficients [A, B, C]."""

    def __init__(self, alpha: float = 0.2, max_missed_frames: int = 10) -> None:
        self.alpha = alpha
        self.max_missed_frames = max_missed_frames
        self.left: Optional[np.ndarray] = None
        self.right: Optional[np.ndarray] = None
        self.left_missed = 0
        self.right_missed = 0

    def _step(
        self, meas: Optional[np.ndarray], state: Optional[np.ndarray], missed: int
    ) -> Tuple[Optional[np.ndarray], int]:
        if meas is None:
            missed += 1
            return (None, missed) if missed > self.max_missed_frames else (state, missed)
        if state is None:
            return meas.copy(), 0
        return self.alpha * meas + (1.0 - self.alpha) * state, 0

    def update(
        self, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        self.left, self.left_missed = self._step(left_fit, self.left, self.left_missed)
        self.right, self.right_missed = self._step(right_fit, self.right, self.right_missed)
        return self.left, self.right


def is_valid_lane_pair(
    left_fit: Optional[np.ndarray],
    right_fit: Optional[np.ndarray],
    h: int,
) -> bool:
    """Reject impossible lane fits (crossing lanes, bad width, or <25m curvature spike)."""
    if left_fit is None or right_fit is None:
        return False
    y = h - 1
    lx = left_fit[0] * y**2 + left_fit[1] * y + left_fit[2]
    rx = right_fit[0] * y**2 + right_fit[1] * y + right_fit[2]
    width_m = (rx - lx) * XM_PER_PIX
    if not (2.2 <= width_m <= 5.2):
        return False

    a_m = left_fit[0] * XM_PER_PIX / (YM_PER_PIX**2)
    b_m = left_fit[1] * XM_PER_PIX / YM_PER_PIX
    denom = abs(2.0 * a_m)
    if denom > 1e-6:
        rad = ((1.0 + (2.0 * a_m * y * YM_PER_PIX + b_m) ** 2) ** 1.5) / denom
        if rad < 25.0:
            return False
    return True


def draw_curved_overlay(
    frame: np.ndarray,
    m_inv: np.ndarray,
    left_fit: Optional[np.ndarray],
    right_fit: Optional[np.ndarray],
) -> np.ndarray:
    """Render curved lane polygon in BEV and unwarp it back onto the road frame."""
    h, w = frame.shape[:2]
    if left_fit is None or right_fit is None:
        return frame

    ploty = np.linspace(0, h - 1, h)
    left_x = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
    right_x = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]

    bev_overlay = np.zeros_like(frame)
    pts_left = np.array([np.transpose(np.vstack([left_x, ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_x, ploty])))])
    pts = np.hstack((pts_left, pts_right)).astype(np.int32)

    cv2.fillPoly(bev_overlay, [pts], (0, 200, 0))
    cv2.polylines(bev_overlay, [pts_left.astype(np.int32)], False, (255, 255, 0), 8)
    cv2.polylines(bev_overlay, [pts_right.astype(np.int32)], False, (255, 0, 255), 8)

    road_overlay = cv2.warpPerspective(bev_overlay, m_inv, (w, h))
    return cv2.addWeighted(frame, 1.0, road_overlay, 0.35, 0)


def process_video(input_path: str, output_path: str) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps_in, (w, h))

    smoother = PolySmoother(alpha=0.2, max_missed_frames=10)
    timings = {"color": 0.0, "edges": 0.0, "roi": 0.0, "bev_poly": 0.0, "smooth_draw": 0.0}
    frame_count = 0

    t_total_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1

        t0 = time.perf_counter()
        mask = isolate_lane_colors(frame)
        t1 = time.perf_counter()
        edges = detect_edges(mask)
        t2 = time.perf_counter()
        roi_edges = apply_roi_mask(edges)
        t3 = time.perf_counter()
        bev_edges, m_inv = warp_to_bev(roi_edges)
        left_fit, right_fit = fit_polynomial_from_prior(bev_edges, smoother.left, smoother.right)
        if not is_valid_lane_pair(left_fit, right_fit, h):
            left_fit, right_fit = None, None
        t4 = time.perf_counter()
        left_s, right_s = smoother.update(left_fit, right_fit)
        annotated = draw_curved_overlay(frame, m_inv, left_s, right_s)
        t5 = time.perf_counter()

        timings["color"] += t1 - t0
        timings["edges"] += t2 - t1
        timings["roi"] += t3 - t2
        timings["bev_poly"] += t4 - t3
        timings["smooth_draw"] += t5 - t4

        writer.write(annotated)

    total_time = time.perf_counter() - t_total_start
    cap.release()
    writer.release()

    print(f"{input_path}: {frame_count} frames in {total_time:.2f}s ({frame_count / total_time:.1f} FPS)")
    for stage, elapsed in timings.items():
        print(f"  {stage:12s}: {(elapsed / frame_count) * 1000:.2f} ms")


if __name__ == "__main__":
    videos = [
        ("data/solidWhiteRight.mp4", "output/solidWhiteRight_curved_out.mp4"),
        ("data/solidYellowLeft.mp4", "output/solidYellowLeft_curved_out.mp4"),
        ("data/challenge.mp4", "output/challenge_curved_out.mp4"),
        ("data/harder_challenge.mp4", "output/harder_challenge_curved_out.mp4"),
    ]
    for inp, outp in videos:
        process_video(inp, outp)
