"""
Option A: Hybrid Deep Learning (ONNX Runtime) + Classical BEV Lane Detection.

Replaces pixel-level color/gradient thresholding with TwinLiteNet semantic
lane-line segmentation (ONNX), then runs our BEV + Prior-Polynomial +
Geometric Sanity Check pipeline.
"""

import os
import time
import cv2
import numpy as np
import onnxruntime as ort

from src.bev_curve import warp_to_bev, fit_polynomial_from_prior
from src.curved_pipeline import PolySmoother, is_valid_lane_pair, draw_curved_overlay


class TwinLiteONNX:
    """ONNX Runtime wrapper for TwinLiteNet lane-line segmentation."""

    def __init__(self, onnx_path: str = "models/twinlitenet.onnx") -> None:
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_lane_mask(self, bgr_frame: np.ndarray) -> np.ndarray:
        h, w = bgr_frame.shape[:2]
        img = cv2.resize(bgr_frame, (640, 360))
        img = img[:, :, ::-1].astype(np.float32) / 255.0  # BGR -> RGB, [0, 1]
        img = np.transpose(img, (2, 0, 1))[None, ...]     # (1, 3, 360, 640)

        _, ll_logits = self.session.run(None, {self.input_name: img})
        # ll_logits shape: (1, 2, 360, 640) -> class 1 is lane line
        ll_pred = np.argmax(ll_logits[0], axis=0).astype(np.uint8) * 255
        return cv2.resize(ll_pred, (w, h), interpolation=cv2.INTER_NEAREST)


def process_video_onnx(input_path: str, output_path: str, detector: TwinLiteONNX) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    smoother = PolySmoother(alpha=0.2, max_missed_frames=10)
    timings = {"dl_onnx": 0.0, "bev_poly": 0.0, "smooth_draw": 0.0}
    frame_count = 0
    t_total = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1

        t0 = time.perf_counter()
        mask = detector.predict_lane_mask(frame)
        t1 = time.perf_counter()
        bev_mask, m_inv = warp_to_bev(mask)
        lf, rf = fit_polynomial_from_prior(bev_mask, smoother.left, smoother.right)
        if not is_valid_lane_pair(lf, rf, h):
            lf, rf = None, None
        t2 = time.perf_counter()
        lf_s, rf_s = smoother.update(lf, rf)
        out = draw_curved_overlay(frame, m_inv, lf_s, rf_s)
        t3 = time.perf_counter()

        timings["dl_onnx"] += t1 - t0
        timings["bev_poly"] += t2 - t1
        timings["smooth_draw"] += t3 - t2
        writer.write(out)

    elapsed = time.perf_counter() - t_total
    cap.release()
    writer.release()
    print(f"[ONNX] {input_path}: {frame_count} frames in {elapsed:.2f}s ({frame_count / elapsed:.1f} FPS)")
    for k, v in timings.items():
        print(f"  {k:12s}: {(v / frame_count) * 1000:.2f} ms")


if __name__ == "__main__":
    det = TwinLiteONNX()
    videos = [
        ("data/solidWhiteRight.mp4", "output/dl_onnx/solidWhiteRight_onnx.mp4"),
        ("data/solidYellowLeft.mp4", "output/dl_onnx/solidYellowLeft_onnx.mp4"),
        ("data/challenge.mp4", "output/dl_onnx/challenge_onnx.mp4"),
        ("data/harder_challenge.mp4", "output/dl_onnx/harder_challenge_onnx.mp4"),
    ]
    for inp, outp in videos:
        process_video_onnx(inp, outp, det)
