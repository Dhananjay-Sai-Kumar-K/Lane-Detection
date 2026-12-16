# Lane Detection — Classical CV to Hybrid Deep Learning (ADAS)

A step-by-step, benchmarked lane detection project built to explore real-world ADAS perception challenges—starting from classical computer vision, pushing it to its mathematical limits, and transitioning to Deep Learning.

---

## 1. Phase 1: Classical CV Baseline (`src/pipeline.py`)
**Pipeline:** `HLS Color Mask` → `Gaussian Blur + Canny` → `Trapezoidal ROI` → `HoughLinesP + Slope Filter` → `EMA Smoothing`

- **Strength:** Ultra-fast on CPU (**78.8 FPS** on `solidWhiteRight.mp4`, **90.5 FPS** on `solidYellowLeft.mp4`).
- **Struggles:**
  1. **Straight-line assumption:** `HoughLinesP` fits $x = m'y + b'$, which cuts across tight bends.
  2. **Fixed HLS thresholds:** Under deep tree shadows, lane markings disappear; under bright glare, sunlit asphalt floods the white mask.
  3. **Fixed ROI:** Pitching uphill/downhill shifts the horizon out of the static trapezoid.

---

## 2. Phase 2: Pushing Classical CV to Its Limits (`src/curved_pipeline.py`)
To handle curves and harsh lighting without a neural network, we upgraded the pipeline in stages:
1. **Bird's-Eye View (BEV) + 2nd-Order Polynomials (`src/bev_curve.py`):**
   - Inverse Perspective Mapping ($3 \times 3$ homography) removes $\frac{1}{Z}$ perspective distortion.
   - Sliding-window search + `np.polyfit` fits $x = Ay^2 + By + C$.
2. **Diagnostic on `harder_challenge.mp4` (1,199 frames):**
   - Left-lane dropouts: **61** (5.1%) | Right-lane dropouts: **19** (1.6%)
   - Unrealistic curvature spikes (`< 30 m`): **58** (4.8%)
   - Wild lateral offset (`> 1.5 m`): **79** (6.6%)
3. **CLAHE + LAB `B`-channel + Sobel-X (`src/color_filter.py`):**
   - Cut left-lane dropouts **61 → 4 (-93%)**, right-lane dropouts **19 → 3 (-84%)**, and wild offsets **79 → 52 (-34%)**.
4. **Prior-Polynomial Tracking + Geometric Sanity Checks:**
   - Searches `±60 px` around the previous curve (`bev_poly` latency **6.83 ms → 5.95 ms**) and rejects impossible lane widths (`< 2.2 m` or `> 5.2 m`) or curvature spikes (`< 25 m`).

**Why Classical CV Still Hits a Ceiling:** Pixel-level color/gradient filters have no semantic context—a sharp tree-shadow edge or tar seam can still mimic a lane line.

---

## 3. Phase 3: Hybrid Deep Learning + BEV (`src/dl_onnx_pipeline.py`, `src/dl_pytorch_pipeline.py`)
We are now integrating **Deep Learning (`TwinLiteNet`)** to replace pixel-level thresholding with semantic lane-line segmentation, while keeping our BEV + Prior-Polynomial + Sanity Check geometry:

| Video | Classical Curved | DL-ONNX (CPU) | DL-PyTorch (CUDA) |
|---|---|---|---|
| `solidWhiteRight.mp4` (`540p`) | 60.7 FPS | 12.2 FPS | **30.4 FPS** |
| `solidYellowLeft.mp4` (`540p`) | 66.6 FPS | 11.8 FPS | **32.0 FPS** |
| `challenge.mp4` (`720p`) | 35.3 FPS | 9.8 FPS | **18.4 FPS** |
| `harder_challenge.mp4` (`720p`) | 21.8 FPS | 11.0 FPS | **21.9 FPS** |
