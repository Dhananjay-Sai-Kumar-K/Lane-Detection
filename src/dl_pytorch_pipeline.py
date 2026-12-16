"""
Option B: Hybrid Deep Learning (PyTorch + CUDA) + Classical BEV Lane Detection.

Runs TwinLiteNet on GPU (CUDA) for semantic lane-line segmentation, then feeds
the mask into our BEV + Prior-Polynomial + Geometric Sanity Check pipeline.
"""

import os
import time
import cv2
import numpy as np
import torch

from src.twinlitenet_model import TwinLiteNet
from src.bev_curve import warp_to_bev, fit_polynomial_from_prior
from src.curved_pipeline import PolySmoother, is_valid_lane_pair, draw_curved_overlay


class TwinLitePyTorch:
    """PyTorch wrapper for TwinLiteNet lane-line segmentation."""

    def __init__(self, weights_path: str = "models/twinlitenet_best.pth") -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TwinLiteNet().to(self.device)
        sd = {
            k.replace("module.", ""): v
            for k, v in torch.load(weights_path, map_location=self.device, weights_only=True).items()
        }
        self.model.load_state_dict(sd)
        self.model.eval()

    @torch.inference_mode()
    def predict_lane_mask(self, bgr_frame: np.ndarray) -> np.ndarray:
        h, w = bgr_frame.shape[:2]
        img = cv2.resize(bgr_frame, (640, 360))
        img = img[:, :, ::-1].astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).unsqueeze(0).to(self.device)

        _, ll_logits = self.model(tensor)
        ll_pred = torch.argmax(ll_logits[0], dim=0).byte().cpu().numpy() * 255
        return cv2.resize(ll_pred, (w, h), interpolation=cv2.INTER_NEAREST)


def process_video_pytorch(input_path: str, output_path: str, detector: TwinLitePyTorch) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    smoother = PolySmoother(alpha=0.2, max_missed_frames=10)
    timings = {"dl_pytorch": 0.0, "bev_poly": 0.0, "smooth_draw": 0.0}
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

        timings["dl_pytorch"] += t1 - t0
        timings["bev_poly"] += t2 - t1
        timings["smooth_draw"] += t3 - t2
        writer.write(out)

    elapsed = time.perf_counter() - t_total
    cap.release()
    writer.release()
    print(f"[PyTorch-{detector.device}] {input_path}: {frame_count} frames in {elapsed:.2f}s ({frame_count / elapsed:.1f} FPS)")
    for k, v in timings.items():
        print(f"  {k:12s}: {(v / frame_count) * 1000:.2f} ms")


if __name__ == "__main__":
    det = TwinLitePyTorch()
    videos = [
        ("data/solidWhiteRight.mp4", "output/dl_pytorch/solidWhiteRight_pytorch.mp4"),
        ("data/solidYellowLeft.mp4", "output/dl_pytorch/solidYellowLeft_pytorch.mp4"),
        ("data/challenge.mp4", "output/dl_pytorch/challenge_pytorch.mp4"),
        ("data/harder_challenge.mp4", "output/dl_pytorch/harder_challenge_pytorch.mp4"),
    ]
    for inp, outp in videos:
        process_video_pytorch(inp, outp, det)
