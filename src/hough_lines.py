"""
4
Probabilistic Hough Transform and slope-based lane line fitting.

Addresses:
- Q16: Standard Hough (HoughLines) vs Probabilistic Hough (HoughLinesP).
- Q17: Slope filtering to separate left lane, right lane, and horizontal noise.

fns used: cv2.HoughLinesP - 
Imagine your Canny edge detector gives you these scattered pixels:
Our goal is to detect straight-line segments from these pixels.

For example, instead of having hundreds of edge pixels, we want something like:
[x1, y1, x2, y2]
- (x1, y1) = starting point.
- (x2, y2) = ending point.
That's what HoughLinesP() helps us obtain.


rho=x*cos(theta)+y*sin(theta)
- \(\rho\) = perpendicular distance from the origin to the line.
- \(\theta\) = angle of that perpendicular line.

rho = 2.0: resolution controls how precisely the algorithm divides the distance parameter.
- Smaller rho resolution = finer distance divisions.
- Larger rho resolution = coarser distance divisions.
For example, 1 pixel gives finer resolution than 2 pixels.

theta = np.pi / 180 - This controls angular resolution.
Our value means the Hough accumulator checks angular bins separated by 1 degree.
For example: 0deg, 1deg, 2deg etc
This determines how finely possible line orientations are represented.

threshold = 20 - The threshold determines the minimum number of votes needed for a line candidate to be accepted.
Imagine:
Candidate line	Votes
Line A	8
Line B	15
Line C	25
Line D	40
With:
threshold = 20
Lines C and D have enough votes, while A and B do not.
Think of it as a minimum evidence requirement.
- Higher threshold → fewer, more strongly supported detections.
- Lower threshold → more detections, including potentially noisy ones.

min_line_length = 25 - This controls the minimum acceptable length of a detected line segment, in pixels.
Because road images contain many tiny edges:
- Road texture.
- Small cracks.
- Noise.
- Unwanted objects.
We generally don't want every tiny edge to become a lane candidate.

max_line_gap = 20 - allows a gap of up to approximately 20 pixels when deciding whether aligned segments can be connected.
This is especially useful for road lane detection.
Imagine a lane marking is partially faded or interrupted.
Our edge detector might produce:
      |
      |

      |
      |
There is a small gap between two edge segments.
HoughLinesP can join nearby aligned segments if the gap between them is sufficiently small.
Our setting:
- Smaller gap → less joining.
- Larger gap → more joining.


"""

from typing import Optional, Tuple
import cv2
import numpy as np

Line = Tuple[int, int, int, int]


def detect_hough_segments(
    roi_edges: np.ndarray,
    rho: float = 2.0,
    theta: float = np.pi / 180,
    threshold: int = 20,
    min_line_length: int = 25,
    max_line_gap: int = 20,
) -> Optional[np.ndarray]:
    """Run Probabilistic Hough Transform (HoughLinesP) on masked edge image."""
    return cv2.HoughLinesP(
        roi_edges,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

'''
Until now, HoughLinesP() was detecting lots of individual line segments. But a single lane marking might produce 
5, 10, or even 20 separate segments. We don't want to display all those fragments.
We want to combine them into one representative left lane and one representative right lane.
That's exactly what this function helps us do.

segments - A collection of (slope, intercept) pairs.
segments = [    (-1.2, 900),    (-1.1, 880),    (-1.3, 920)]
These represent three detected line segments, expressed mathematically as: y=mx+c

y_bottom
The vertical coordinate where we want our final lane line to end.

y_top
The vertical coordinate where we want our final lane line to begin.
'''
def _average_slope_intercept(
    segments: list[tuple[float, float]],
    y_bottom: int,
    y_top: int,
) -> Optional[Line]:
    
    if not segments:
        return None

    '''detected segments have now been represented by one average mathematical line
    axis=0 means calculate the mean vertically, column by column.'''
    slope, intercept = np.mean(segments, axis=0)

    '''Reject almost-horizontal lines'''
    if abs(slope) < 1e-6:
        return None
    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)
    return (x_bottom, y_bottom, x_top, y_top)



'''
So far, HoughLinesP() has detected individual line segments. Then _average_slope_intercept() showed us 
how to combine multiple segments into one representative line.

But we still have a problem:
How do we know which detected segments belong to the left lane and which belong to the right lane?
That's exactly what fit_lane_lines() does.

It performs four jobs:
1. Separates left-lane and right-lane candidates.
2. Rejects horizontal and excessively steep segments.
3. Converts each segment into a mathematical line equation.
4. Averages each group into one final left line and one final right line.

In a typical forward-facing camera image:
- The left lane boundary appears to rise towards the right as it moves away from you.
- The right lane boundary appears to rise towards the left as it moves away from you.
This gives us an important property: the left and right lane boundaries generally have opposite slopes.

In normal mathematics, we usually imagine:
- X increases towards the right.
- Y increases upwards.
In images:
- X increases towards the right.
- Y increases downwards.

fns: fit_lane_lines
Parameter	Meaning
segments	Line segments detected by HoughLinesP
img_height	Height of the original image in pixels
top_y_ratio	How high the projected lane lines should extend
min_slope	Minimum acceptable absolute slope
max_slope	Maximum acceptable absolute slope

it returns two values:
left_line, right_line
Each can either be a line represented by four coordinates or None if no suitable line was found.
'''
def fit_lane_lines(
    segments: Optional[np.ndarray],
    img_height: int,
    top_y_ratio: float = 0.62,
    min_slope: float = 0.5,
    max_slope: float = 2.5,
) -> Tuple[Optional[Line], Optional[Line]]:
    """
    Filter Hough segments by slope and average into left/right lane lines.

    In image coordinates (y increases downward):
    - Left lane goes bottom-left -> top-right: negative slope (-2.5 <= m <= -0.5).
    - Right lane goes bottom-right -> top-left: positive slope (0.5 <= m <= 2.5).
    - |m| < 0.5 is horizontal noise (crosswalks, shadows, tar seams).
    """
    if segments is None:
        return None, None

    left_fit: list[tuple[float, float]] = []
    right_fit: list[tuple[float, float]] = []

    '''
    Suppose HoughLinesP returns four segments:
    segments = np.array([    [[100, 600, 300, 400]],    [[150, 580, 350, 380]],    
    [[900, 400, 1100, 600]],    [[500, 500, 800, 500]]])

    Why reshape(-1)?

    Because HoughLinesP typically returns segments in this structure:
    segments.shape = (N, 1, 4)

    For one segment:
    seg = np.array([[100, 600, 300, 400]])

    Its shape is:
    (1, 4)

    Calling:
    seg.reshape(-1)

    flattens it into:
    [100, 600, 300, 400] Think of reshape(-1) as removing unnecessary nested dimensions so we can access the four coordinates directly.
    '''
    for seg in segments:
        x1, y1, x2, y2 = seg.reshape(-1)

        '''Division by zero is undefined. So we skip this segment using continue.'''
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if not (min_slope <= abs(slope) <= max_slope):
            continue
        intercept = y1 - slope * x1
        if slope < 0:
            left_fit.append((slope, intercept))
        else:
            right_fit.append((slope, intercept))

        '''We have converted the segment from four coordinates into a mathematical equation.
            Why is this useful?
            Because now we can average multiple detected segments mathematically.
        '''

    y_bottom = img_height
    y_top = int(img_height * top_y_ratio)
    left_line = _average_slope_intercept(left_fit, y_bottom, y_top)
    right_line = _average_slope_intercept(right_fit, y_bottom, y_top)
    return left_line, right_line
