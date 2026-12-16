"""
Color space & gradient filtering for isolating white and yellow lane markings.

Addresses Q23 & Q21: Combines CLAHE local contrast normalization, HLS,
LAB (B-channel for yellow), and Sobel-X directional gradients to handle
harsh sunlight, glare, and deep tree shadows.

You've upgraded the first stage of your lane-detection pipeline: lane-pixel detection.

Previously, your program mainly asked:
"Is this pixel bright enough to be a white lane marking, or yellow enough to be a yellow lane marking?"

Now it asks a more intelligent set of questions:
1. Does this region have enough local contrast to reveal a lane marking, even in a shadow?
2. Does its colour look like a yellow marking, compared with grey asphalt?
3. Does its colour fall within the expected white or yellow ranges in HLS?
4. Does it have an edge structure consistent with a lane marking?
These are different types of visual evidence. You're combining them so that one technique can help when another struggles.
"""

import cv2
import numpy as np

'''
CLAHE: making locally invisible lane markings easier to see
Technique 1 — Local contrast enhancement
3.1 First understand contrast
Imagine a white lane marking under a tree shadow.

The lane might be brighter than the surrounding asphalt, but both are dark.

Contrast is the difference between the visual values of neighbouring regions or objects.
Your old fixed threshold doesn't directly ask whether the lane is brighter than its surroundings. 
It asks whether its absolute lightness is above a fixed number.
CLAHE tackles this by enhancing contrast locally.

3.2 What is histogram equalization?
Before understanding CLAHE, understand a histogram.
A grayscale image contains pixel intensity values from 0 to 255.
A histogram counts how many pixels have each intensity.

3.3 Why not use ordinary histogram equalization?
Here's the problem.
Imagine one half of your image is in deep shadow and another half is in sunlight.
If you perform histogram equalization on the entire image, both regions influence the same intensity mapping.
A mapping that is helpful for the shadow may not be suitable for sunlight.
This is why local histogram equalization is useful.
Instead of treating the whole image as one region, it enhances smaller neighbourhoods independently.

3.4 What does CLAHE stand for?
Contrast Limited Adaptive Histogram Equalization.

Let's break down each word.
- Contrast: It enhances differences between intensity values.
- Limited: It limits excessive contrast amplification.
- Adaptive: It adjusts the mapping according to local image regions.
- Histogram Equalization: It uses the intensity distribution to calculate the mapping.
Imagine dividing an image into a grid of smaller tiles.

What does "contrast limited" mean?
Suppose one tile contains a very large number of pixels with nearly identical intensities.
Unrestricted histogram equalization could amplify small variations and noise excessively.
CLAHE clips the histogram at a configured limit and redistributes the clipped excess.
This restricts how aggressively contrast is enhanced.

clipLimit=2.0	Controls contrast amplification limiting
tileGridSize=(8,8)	Divides the image into 8 tiles across and 8 tiles down
Notice that (8, 8) does not mean each tile is 8×8 pixels. It means there are 8×8 tiles across the image.

The exact resulting tile dimensions depend on the image resolution.
A crucial detail: CLAHE doesn't know what a lane marking is. It enhances local contrast everywhere, 
including noise, road texture and unwanted objects.
It improves visibility; it doesn't understand semantics.

Which channel should CLAHE be applied to?
A common approach is to convert BGR to LAB and apply CLAHE to the L channel:
Why the L channel?
Because it represents lightness. You can improve local brightness contrast without deliberately changing 
the colour-opponent channels.
This separation is useful when you want to enhance visibility while keeping the colour information 
available for subsequent detection.

Sobel-X detects intensity transitions. It does not detect lane markings specifically

A dark-to-bright transition and a bright-to-dark transition have opposite signs.
For lane detection, we're often interested in the strength of the transition rather than its direction.
So we commonly take the absolute value:

more flexible combination might be:
\[
Final=(HLS_{\text{white}}\lor LAB_{\text{yellow}})
\land G
\]
'''

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def isolate_lane_colors(bgr_frame: np.ndarray) -> np.ndarray:
    """
    Isolate white and yellow lane markings using CLAHE + HLS + LAB + Sobel-X.

    Returns:
        Binary mask (uint8, 0 or 255) of candidate lane pixels.
    """
    # 1. Local contrast normalization on Lightness (HLS) to recover shadowed markings
    hls = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HLS)
    l_eq = _CLAHE.apply(hls[:, :, 1])
    s_ch = hls[:, :, 2]

    # White mask: high local lightness
    white_mask = cv2.inRange(l_eq, 210, 255)

    # 2. LAB B-channel: isolates yellow independently of brightness/shadows
    lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
    b_ch = lab[:, :, 2]
    yellow_lab = cv2.inRange(b_ch, 150, 255)
    yellow_hls = cv2.inRange(hls, np.array([15, 30, 100], dtype=np.uint8), np.array([35, 220, 255], dtype=np.uint8))
    yellow_mask = cv2.bitwise_or(yellow_lab, yellow_hls)

    # 3. Sobel-X directional gradient: rejects broad glare blobs & horizontal shadows
    sobelx = cv2.Sobel(l_eq, cv2.CV_64F, 1, 0, ksize=3)
    abs_sobelx = np.absolute(sobelx)
    max_val = np.max(abs_sobelx)
    scaled_sobel = np.uint8(255 * abs_sobelx / max_val) if max_val > 0 else np.zeros_like(l_eq)
    grad_mask = cv2.inRange(scaled_sobel, 25, 255)

    # Combine: strong yellow OR (white AND vertical edge) OR (high saturation AND vertical edge)
    sat_grad = cv2.bitwise_and(cv2.inRange(s_ch, 140, 255), grad_mask)
    white_grad = cv2.bitwise_and(white_mask, grad_mask)
    combined = cv2.bitwise_or(yellow_mask, cv2.bitwise_or(white_grad, sat_grad))
    return combined


def apply_color_mask(bgr_frame: np.ndarray) -> np.ndarray:
    """Keep only pixels that match the white/yellow lane color+gradient mask."""
    mask = isolate_lane_colors(bgr_frame)
    return cv2.bitwise_and(bgr_frame, bgr_frame, mask=mask)
