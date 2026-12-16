"""
Bird's-Eye View (BEV) perspective transform and 2nd-order polynomial lane fitting.

Addresses Q20: Adapting straight-line Hough fitting to sharp curved lanes using
inverse perspective mapping (IPM), sliding-window pixel search, and x = Ay^2 + By + C.

First, understand the problem created by the camera.
Imagine you are sitting inside a car looking straight ahead.
A road may have lane boundaries that are physically parallel. But in your camera image, 
they appear to move closer together as they go farther away.
This is called perspective.

The camera is looking at a 3D road surface and projecting it onto a 2D image.


"""

from typing import Optional, Tuple
import cv2
import numpy as np


def get_bev_matrices(width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute perspective transform M (road -> BEV) and inverse M_inv (BEV -> road).
    These four points outline a trapezoid on the road."""
    src = np.float32(
        [
            [width * 0.43, height * 0.63],
            [width * 0.57, height * 0.63],
            [width * 0.90, height * 0.98],
            [width * 0.10, height * 0.98],
        ]
    )
    '''Conceptually, the perspective transform takes the narrow top of the trapezoid and 
    spreads it out into a rectangle.This makes lane boundaries more consistently 
    spaced in the transformed image.'''

    dst = np.float32(
        [
            [width * 0.25, 0],
            [width * 0.75, 0],
            [width * 0.75, height],
            [width * 0.25, height],
        ]
    )
    '''This calculates a 3X3 transformation matrix.
    It is called a homography.
    Why a matrix?
    Because it maps a point in the original image to its new position in the BEV image.
    
    Mental model: getPerspectiveTransform() calculates the mathematical mapping that sends your 
    four selected source points to your four selected destination points.'''

    m = cv2.getPerspectiveTransform(src, dst)
    m_inv = cv2.getPerspectiveTransform(dst, src)
    return m, m_inv


def warp_to_bev(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Warp an image or binary mask into Bird's-Eye View."""
    h, w = image.shape[:2]
    m, m_inv = get_bev_matrices(w, h)

    '''
    You have calculated the transformation matrix. Now you actually apply it to every output pixel.
    - image: original image or binary mask.
    - m: perspective transformation.
    - (w, h): output width and height.
    - INTER_LINEAR: interpolation method used when sampling pixel values.

    Why interpolation?
    After transforming coordinates, a pixel in the output may map to a non-integer location in the 
    input image.
    For example, it might map to:
    (250.4,\ 310.7)
    There is no pixel exactly at that coordinate, so OpenCV estimates its value from nearby pixels.

    That is interpolation.
    For binary masks, nearest-neighbour interpolation (cv2.INTER_NEAREST) is often preferable
    because linear interpolation can introduce intermediate grey values around boundaries. 
    Your current implementation uses linear interpolation.
    '''

    bev = cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_LINEAR)
    return bev, m_inv

'''
Before reading the code, understand what it needs to accomplish.
A polynomial needs data points.

For example:
(y_1,x_1), (y_2,x_2), \ldots, (y_n,x_n)


But where do those points come from?

They come from the white pixels in your binary lane mask.
- White pixels represent candidate lane markings.
- Black pixels represent background.
The problem is that the image may contain thousands of white pixels. Some belong to the left lane, some to the right lane, and some may be noise.

Your function must separate those pixels into two groups.

It uses two techniques:
1. A histogram to estimate where the two lanes begin.
2. Sliding windows to follow each lane upward.


'''
def fit_polynomial_lanes(
    bev_mask: np.ndarray,
    n_windows: int = 9,
    margin: int = 80,
    minpix: int = 40,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Fit 2nd-order polynomials x = Ay^2 + By + C to left and right lanes in BEV.

    bev_mask[h // 2 :, :]
    selects the bottom half of the BEV image.
    Why the bottom half?
    Because it is usually closer to the vehicle, and lane markings are often easier to identify there.

    np.sum(bev_mask[h // 2 :, :], axis=0)
    adds pixel values vertically, column by column.
    """
    h, w = bev_mask.shape[:2]
    histogram = np.sum(bev_mask[h // 2 :, :], axis=0)


    '''Step two: find the starting x-coordinates
    
    The histogram is divided into two halves:'''
    midpoint = w // 2

    '''     np.argmax(...)
    returns the index of the largest value.
    That gives you the strongest candidate lane-pixel column in the left half.'''
    leftx_base = int(np.argmax(histogram[:midpoint]))

    '''
    But why add midpoint?
    Because np.argmax() returns an index relative to the sliced array, not the original image.
    The real image coordinate is:
    x=300+640=940

    Important assumption: this method expects the two lanes to appear on 
    opposite halves of the image. A distracting white object, road marking 
    or strong noise can produce a misleading histogram peak. Also, if the histogram is
    completely zero, argmax() still returns an index; this code does not explicitly 
    reject that false starting position.
    '''
    rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

    '''5. Sliding windows: how the algorithm follows a curve

    This is probably the most important algorithmic part of the new implementation.
    Imagine we know the bottom of the left lane is at:

    x=300
    But the lane curves as we move upward through the image.
    Notice the lane's horizontal position changes.
    If we searched for every lane pixel around \(x=300\), we would miss the upper part of the curve.

    We need a search region that follows the lane.
    That is exactly what sliding windows do.
    
    '''
    window_height = h // n_windows

    '''Get all nonzero pixels
    For a 2D image, nonzero() returns the coordinates of all pixels whose values are nonzero.
    
    The nonzero coordinates contain the first three pixels, but not the fourth.

    nonzeroy contains all their y-coordinates.
    nonzerox contains all their x-coordinates.
    
    '''
    nonzero = bev_mask.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    '''Create the search windows'''

    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_inds = []
    right_lane_inds = []

    '''The two current x-positions represent the centres of your search windows.'''

    for window in range(n_windows):
        win_y_low = h - (window + 1) * window_height
        win_y_high = h - window * window_height

        '''What is margin?
        
        Suppose:
        leftx_current = 300margin = 80

        Your left search window spans:

        300-80  <= x <=  300+80
        220  <= x <=  380

        That is a 160-pixel-wide search region.
        The right search window is calculated the same way.

        The concept is simple:
        Instead of searching the entire image for left lane pixels, search in a 
        limited box around the expected lane location.
        This reduces the chance of mixing up pixels from other objects and markings.'''

        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        '''How does it identify pixels inside the window
        
        This is a combination of four conditions.

        A pixel must satisfy:
        1. Its y-coordinate is within the current horizontal band.
        2. Its x-coordinate is within the left window.
        3. All conditions must be true.
        The & operator means element-wise logical AND.

        The .nonzero()[0] at the end returns the indices of the pixels that satisfy 
        these conditions in your nonzerox and nonzeroy arrays.
        These are indices into the nonzero-coordinate arrays, not the actual x-coordinates.
        The right-side logic works identically.'''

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

        '''The clever part: recentering the window
        This is what allows the window to follow a curve.

        Suppose your current window finds these left-lane pixel x-coordinates:
        [310, 312, 315, 318, 320]

        Their average is:
        {310+312+315+318+320}/{5}   =  \bar{x}=315

        So the next search window moves its centre to:
        leftx_current = 315

        Previously it was 300.
        Now it searches near 315 in the next window above.

        Suppose the next group contains:
        [330, 334, 338, 340]

        Its average is:
        335.5
        The next window moves again.'''

        if len(good_left) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left]))
        if len(good_right) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right]))

    '''Why this is better than Hough for the curved case
    Let's connect it to your previous implementation.
    The Hough-based method was collecting candidate line segments and averaging 
    their slopes and intercepts.

    The sliding-window method is collecting many local lane pixels and adapting the 
    search location as it moves through the image.
    
    How does np.polyfit() turn those pixels into a curved lane?
    
    Now we have:
    left_lane_indsright_lane_inds

    These contain the indices of the pixels found by all nine windows.
    Your code combines them

    Now we have:
    left_lane_inds
    right_lane_inds

    These contain the indices of the pixels found by all nine windows.
    Your code combines them:
    '''

    left_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=int)
    right_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=int)

    '''Why concatenate?
    Each window found a separate group of pixel indices.

    Window 1 → [0, 1, 2, 3]
    Window 2 → [4, 5, 6]
    Window 3 → [7, 8, 9, 10]

    You want all of these together
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    Now you can retrieve the actual coordinates from the original nonzero arrays.
    6.1 Retrieve left lane coordinates
    
    
    Why least-squares fitting?
    The 2 tells NumPy to fit a second-degree polynomial.

    What is it trying to find?
    Three coefficients:
    A,B,C

    such that:
    x_i\approx Ay_i^2+By_i+C

    for all detected left-lane pixels.
    Because image pixels are noisy, the polynomial usually won't pass through every individual point.
    Instead, it finds the coefficients that minimize the sum of squared errors
    This is called least-squares polynomial regression.
    It tries to find a curve that best fits the collection of points overall.'''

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


def fit_polynomial_from_prior(
    bev_mask: np.ndarray,
    prev_left: Optional[np.ndarray],
    prev_right: Optional[np.ndarray],
    margin: int = 60,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Search within +/-margin of previous polynomials; fall back to sliding window if lost."""
    if prev_left is None or prev_right is None:
        return fit_polynomial_lanes(bev_mask)

    nonzero = bev_mask.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    left_center = prev_left[0] * (nonzeroy**2) + prev_left[1] * nonzeroy + prev_left[2]
    right_center = prev_right[0] * (nonzeroy**2) + prev_right[1] * nonzeroy + prev_right[2]

    left_inds = (nonzerox > left_center - margin) & (nonzerox < left_center + margin)
    right_inds = (nonzerox > right_center - margin) & (nonzerox < right_center + margin)

    if np.sum(left_inds) < 50 or np.sum(right_inds) < 50:
        return fit_polynomial_lanes(bev_mask)

    left_fit = np.polyfit(nonzeroy[left_inds], nonzerox[left_inds], 2)
    right_fit = np.polyfit(nonzeroy[right_inds], nonzerox[right_inds], 2)
    return left_fit, right_fit