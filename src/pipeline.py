"""
End-to-end Classical Lane Detection pipeline with per-stage latency profiling.

Addresses:
- Q13: Step-by-step lane detection pipeline walkthrough.
- Q24: Real measured FPS and computational bottleneck analysis.


fns used:
1. cv2.VideoCapture- VideoCapture creates a video reader.
It doesn't immediately give you the entire video as a NumPy array.
Instead, it gives you an object that can retrieve frames sequentially., 

- frame: The actual image as a NumPy array.

FileNotFoundError, 
cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT
2. cv2.CAP_PROP_FPS,  

Reads the video properties
Why?
Your output video should have the same frame dimensions and normally the same 
playback frame rate as the input.

cv2.VideoWriter_fourcc,
VideoWriter	Writes processed frames into a new video
fourcc specifies the video codec.
mp4v is the codec identifier being requested here.
The writer expects frames with the configured dimensions and frame rate.


"""

import time
import cv2
import numpy as np

from src.color_filter import isolate_lane_colors
from src.edges import detect_edges
from src.roi import apply_roi_mask
from src.hough_lines import detect_hough_segments, fit_lane_lines
from src.smoothing import LaneSmoother


def draw_lane_overlay(frame: np.ndarray, left_line, right_line) -> np.ndarray:
    """Draw semi-transparent lane polygon and lane lines onto the frame."""
    overlay = frame.copy()
    if left_line is not None:
        cv2.line(overlay, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (0, 255, 0), 8)
    if right_line is not None:
        cv2.line(overlay, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (0, 255, 0), 8)

    if left_line is not None and right_line is not None:
        pts = np.array(
            [
                [
                    (left_line[0], left_line[1]),
                    (left_line[2], left_line[3]),
                    (right_line[2], right_line[3]),
                    (right_line[0], right_line[1]),
                ]
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, pts, (0, 200, 0))

    return cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)


def process_video(input_path: str, output_path: str) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps_in, (w, h))

    '''Remember, lane detection happens independently on each frame.

    But independent detection creates a problem.

    Imagine the detector estimates the left lane's position as:
    Frame 1: x = 200
    Frame 2: x = 210
    Frame 3: x = 195
    Frame 4: x = 215
    Frame 5: x = 205


    The actual road probably hasn't moved that much.
    These fluctuations are detection noise.

    The smoother attempts to reduce that fluctuation by considering previous estimates.
    - alpha=0.2: controls how strongly the new estimate affects the smoothed estimate.
    - max_missed_frames=10: allows a limited number of frames without a valid detection before the previous estimate is discarded, depending on your LaneSmoother implementation.
    This is the first place where your pipeline starts using information from previous frames.

    Without smoothing, each frame is processed independently.
    With smoothing, the pipeline has a small amount of temporal memory.'''
    smoother = LaneSmoother(alpha=0.2, max_missed_frames=10)
    timings = {"color": 0.0, "edges": 0.0, "roi": 0.0, "hough": 0.0, "smooth_draw": 0.0}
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
        segs = detect_hough_segments(roi_edges)
        left, right = fit_lane_lines(segs, h)
        t4 = time.perf_counter()
        
        left_s, right_s = smoother.update(left, right)
        annotated = draw_lane_overlay(frame, left_s, right_s)
        t5 = time.perf_counter()

        timings["color"] += t1 - t0
        timings["edges"] += t2 - t1
        timings["roi"] += t3 - t2
        timings["hough"] += t4 - t3
        timings["smooth_draw"] += t5 - t4

        writer.write(annotated)

    total_time = time.perf_counter() - t_total_start
    cap.release()
    writer.release()

    print(f"Processed {frame_count} frames in {total_time:.2f}s ({frame_count / total_time:.1f} FPS)")
    print("Per-stage average latency (ms/frame):")
    for stage, elapsed in timings.items():
        print(f"  {stage:12s}: {(elapsed / frame_count) * 1000:.2f} ms")


if __name__ == "__main__":
    process_video("data/solidWhiteRight.mp4", "output/solidWhiteRight_out.mp4")
