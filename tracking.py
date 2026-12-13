
import cv2
import mediapipe as mp
import time
from pathlib import Path


MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# Connections between finger joints
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

FINGERTIPS = [4, 8, 12, 16, 20]


class HandTracker:

    def __init__(self):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker.create_from_options(
                options
            )
        )

        self.last_timestamp = 0

    def detect(self, frame):
        # Convert OpenCV BGR image to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = time.monotonic_ns() // 1_000_000
        timestamp = max(timestamp, self.last_timestamp + 1)
        self.last_timestamp = timestamp

        result = self.detector.detect_for_video(
            mp_image, timestamp
        )

        return result

    def draw(self, frame, result):
        height, width = frame.shape[:2]

        for hand in result.hand_landmarks:

            points = [
                (int(lm.x * width), int(lm.y * height))
                for lm in hand
            ]

            # Draw connections
            for start, end in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            # Draw landmarks
            for i, point in enumerate(points):

                if i in FINGERTIPS:
                    colour = (255, 0, 255)
                    radius = 7
                else:
                    colour = (0, 255, 255)
                    radius = 4

                cv2.circle(
                    frame, point, radius, colour, -1
                )

        return frame

    def close(self):
        self.detector.close()
