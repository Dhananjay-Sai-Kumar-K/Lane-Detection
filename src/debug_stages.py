"""
Debug & Educational Stage Visualizer.

Generates one intermediate MP4 video per pipeline function in `output/debug_stages/`
so you can visually inspect how each step transforms the raw video into the final output.
"""

import os
import cv2
import numpy as np

from src.color_filter import isolate_lane_colors, apply_color_mask
from src.edges import detect_edges
from src.roi import apply_roi_mask
from src.hough_lines import detect_hough_segments, fit_lane_lines
from src.smoothing import LaneSmoother
from src.bev_curve import warp_to_bev, fit_polynomial_lanes
from src.pipeline import draw_lane_overlay


def _label(img: np.ndarray, text: str) -> np.ndarray:
    """Ensure 3-channel BGR and burn a stage label in the top-left corner."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img = img.copy()
    cv2.rectangle(img, (10, 10), (520, 46), (0, 0, 0), -1)
    cv2.putText(img, text, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return img


def generate_debug_videos(
    input_path: str = "data/solidWhiteRight.mp4",
    out_dir: str = "output/debug_stages",
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    stage_names = [
        "01_color_mask",
        "02_color_masked_bgr",
        "03_canny_edges",
        "04_roi_edges",
        "05_hough_segments",
        "06_fitted_lanes_raw",
        "07_smoothed_lanes",
        "08_bev_polynomial",
    ]
    writers = {
        name: cv2.VideoWriter(os.path.join(out_dir, f"{name}.mp4"), fourcc, fps, (w, h))
        for name in stage_names
    }

    smoother = LaneSmoother(alpha=0.2, max_missed_frames=10)
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # 1. Color mask (HLS white + yellow)
        mask = isolate_lane_colors(frame)
        writers["01_color_mask"].write(_label(mask, "1. isolate_lane_colors() [HLS]"))

        # 2. Color-masked BGR
        masked_bgr = apply_color_mask(frame)
        writers["02_color_masked_bgr"].write(_label(masked_bgr, "2. apply_color_mask() [BGR]"))

        # 3. Gaussian + Canny edges
        edges = detect_edges(mask)
        writers["03_canny_edges"].write(_label(edges, "3. detect_edges() [Blur + Canny]"))

        # 4. ROI-masked edges
        roi_edges = apply_roi_mask(edges)
        writers["04_roi_edges"].write(_label(roi_edges, "4. apply_roi_mask() [Trapezoid]"))

        # 5. Raw HoughLinesP segments
        segs = detect_hough_segments(roi_edges)
        hough_vis = frame.copy()
        if segs is not None:
            for seg in segs:
                x1, y1, x2, y2 = seg.reshape(-1)
                cv2.line(hough_vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        writers["05_hough_segments"].write(_label(hough_vis, "5. detect_hough_segments() [Raw]"))

        # 6. Slope-filtered & averaged lines (unsmoothed)
        left_raw, right_raw = fit_lane_lines(segs, h)
        raw_fit_vis = frame.copy()
        if left_raw is not None:
            cv2.line(raw_fit_vis, (left_raw[0], left_raw[1]), (left_raw[2], left_raw[3]), (0, 255, 255), 6)
        if right_raw is not None:
            cv2.line(raw_fit_vis, (right_raw[0], right_raw[1]), (right_raw[2], right_raw[3]), (0, 255, 255), 6)
        writers["06_fitted_lanes_raw"].write(_label(raw_fit_vis, "6. fit_lane_lines() [Unsmoothed]"))

        # 7. EMA-smoothed lanes
        left_s, right_s = smoother.update(left_raw, right_raw)
        smooth_vis = draw_lane_overlay(frame, left_s, right_s)
        writers["07_smoothed_lanes"].write(_label(smooth_vis, "7. LaneSmoother.update() [EMA]"))

        # 8. Bird's-Eye View + 2nd-order polynomial fit
        bev_mask, _ = warp_to_bev(mask)
        left_poly, right_poly = fit_polynomial_lanes(bev_mask)
        bev_vis = cv2.cvtColor(bev_mask, cv2.COLOR_GRAY2BGR)
        ploty = np.linspace(0, h - 1, h)
        if left_poly is not None:
            lx = left_poly[0] * ploty**2 + left_poly[1] * ploty + left_poly[2]
            pts_l = np.column_stack([lx, ploty]).astype(np.int32)
            cv2.polylines(bev_vis, [pts_l], False, (255, 255, 0), 4)
        if right_poly is not None:
            rx = right_poly[0] * ploty**2 + right_poly[1] * ploty + right_poly[2]
            pts_r = np.column_stack([rx, ploty]).astype(np.int32)
            cv2.polylines(bev_vis, [pts_r], False, (255, 0, 255), 4)
        writers["08_bev_polynomial"].write(_label(bev_vis, "8. warp_to_bev() + fit_polynomial_lanes()"))

    cap.release()
    for wr in writers.values():
        wr.release()

    print(f"Generated {len(stage_names)} debug videos ({frame_idx} frames each) in '{out_dir}/'")


if __name__ == "__main__":
    generate_debug_videos()
