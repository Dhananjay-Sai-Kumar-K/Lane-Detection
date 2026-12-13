"""
Temporal smoothing for lane detection across video frames.

Addresses Q19: Exponential Moving Average (EMA) to eliminate frame-to-frame
jitter and bridge brief detection dropouts (e.g., dashed lines or shadows).

four important state variables
They represent two separate lane boundaries.
Variable	Meaning
_left_state	Previously smoothed left lane coordinates
_right_state	Previously smoothed right lane coordinates
_left_missed	Consecutive frames where left lane wasn't detected
_right_missed	Consecutive frames where right lane wasn't detected

Notice something important.
These variables are initialized in __init__, not inside update().
That means they survive between calls to update().

For example:
smoother = LaneSmoother(alpha=0.2)

smoother.update(left1, right1)  # Frame 1
smoother.update(left2, right2)  # Frame 2
smoother.update(left3, right3)  # Frame 3

All three calls use the same smoother object.
Therefore, the state produced during Frame 1 is available when Frame 2 arrives.
That's how your program remembers previous frames.


_update_side() — the actual smoothing algorithm
It receives three things.
- measurement: the lane detected in the current frame.
- state: the previous smoothed lane coordinates.
- missed: the number of consecutive frames without detection.
It returns two things:
- Updated lane state.
- Updated missed-frame counter.
Now there are three possible situations.

Situation A: First time detecting a lane
No averaging happens here.
Why? Because there is no previous measurement to average with.

Situation B: Lane detected in consecutive frames
This is where EMA happens.

S_t = alpha* X_t  +   (1-alpha)*S_{t-1}
Your alpha is 0.2.
This means:
- Current detection contributes 20%.
- Previous smoothed state contributes 80%.
And this continues for every frame.

Situation C: Lane temporarily disappears
This is an especially important part of your implementation.
Imagine the lane detector cannot find the left lane because of a shadow,
a faded marking, or a temporary detection failure.

What does your smoother do?
It does not immediately delete the previous lane estimate.
Instead, it increments the missed-frame counter.

This is called bridging brief detection dropouts.
One limitation: during these missing frames, the smoother is reusing the old line. 
It is not predicting where the lane has moved. If the vehicle is turning, the 
old line may become inaccurate.


"""

from typing import Optional, Tuple
import numpy as np

Line = Tuple[int, int, int, int]


class LaneSmoother:
    """Smooths left and right lane coordinates across frames using EMA."""

    def __init__(self, alpha: float = 0.2, max_missed_frames: int = 10) -> None:
        self.alpha = alpha
        self.max_missed_frames = max_missed_frames
        self._left_state: Optional[np.ndarray] = None
        self._right_state: Optional[np.ndarray] = None
        self._left_missed = 0
        self._right_missed = 0

    def _update_side(
        self,
        measurement: Optional[Line],
        state: Optional[np.ndarray],
        missed: int,
    ) -> tuple[Optional[np.ndarray], int]:
        
        if measurement is None:
            missed += 1
            if missed > self.max_missed_frames:
                return None, missed
            return state, missed

        meas_arr = np.array(measurement, dtype=np.float32)
        if state is None:
            return meas_arr, 0
        updated = self.alpha * meas_arr + (1.0 - self.alpha) * state
        return updated, 0

    def update(
        self,
        left_line: Optional[Line],
        right_line: Optional[Line],
    ) -> Tuple[Optional[Line], Optional[Line]]:
        
        """Update EMA state for both lanes and return smoothed integer lines."""
        self._left_state, self._left_missed = self._update_side(
            left_line, self._left_state, self._left_missed
        )
        self._right_state, self._right_missed = self._update_side(
            right_line, self._right_state, self._right_missed
        )

        left_out = (
            tuple(self._left_state.astype(int).tolist())
            if self._left_state is not None
            else None
        )
        right_out = (
            tuple(self._right_state.astype(int).tolist())
            if self._right_state is not None
            else None
        )
        return left_out, right_out
