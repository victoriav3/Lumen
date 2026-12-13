
import time
import cv2
from collections import deque


class TimePortal:

    def __init__(self, delay=3.0, storage_fps=20):

        self.delay = delay
        self.interval = 1.0 / storage_fps
        self.last_capture = 0

        self.frames = deque(
            maxlen=int((delay + 2) * storage_fps)
        )

    def update(self, frame):

        now = time.monotonic()

        if now - self.last_capture >= self.interval:

            # Store smaller frames to reduce memory usage
            small = cv2.resize(
                frame, None,
                fx=0.5, fy=0.5,
                interpolation=cv2.INTER_AREA
            )

            self.frames.append((now, small))
            self.last_capture = now

    def get_frame(self, current_frame):

        target = time.monotonic() - self.delay

        for timestamp, frame in reversed(self.frames):

            if timestamp <= target:

                height, width = current_frame.shape[:2]

                return cv2.resize(
                    frame,
                    (width, height),
                    interpolation=cv2.INTER_LINEAR
                )

        return current_frame.copy()
