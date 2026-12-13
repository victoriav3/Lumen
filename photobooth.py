
import cv2
import time
import math
import numpy as np
import os

from pathlib import Path
from datetime import datetime
from photo_strip import create_photo_strip


PHOTO_DIR = Path(__file__).parent / "photos"


class PhotoBooth:

    def __init__(self, countdown=3):

        self.countdown = countdown
        self.capture_at = None
        self.flash_until = 0
        self.message_until = 0

        self.message = ""
        self.locked_filter = "NORMAL"

        self.strip_countdown = 5
        self.strip_mode = False
        self.strip_photos = []
        self.strip_count = 4

        PHOTO_DIR.mkdir(exist_ok=True)

    @property
    def counting(self):
        return self.capture_at is not None

    def start(self, filter_name="NORMAL"):

        if self.counting:
            return

        self.locked_filter = filter_name

        duration = (
            self.strip_countdown
            if self.strip_mode
            else self.countdown
        )

        self.capture_at = (
            time.monotonic() + duration
        )

    
    def start_strip(self):

        if self.counting:
            return

        self.strip_mode = True
        self.strip_photos = []

        self.start("NORMAL")

    
    def cancel(self):

        self.capture_at = None
        self.strip_mode = False
        self.strip_photos = []

        self.message = "Capture cancelled"
        self.message_until = time.monotonic() + 2


    def save_photo(self, frame):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        filename = f"Lumen_{timestamp}.jpg"
        path = PHOTO_DIR / filename

        success = cv2.imwrite(
            str(path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 98]
        )

        if success:
            print(f"Photo saved: {path}")
            return True

        print("Could not save photo.")
        return False

    
    def update(self, frame):

        now = time.monotonic()

        if (
            self.counting
            and now >= self.capture_at
        ):

            self.capture_at = None

            if not self.save_photo(frame):

                self.message = "SAVE FAILED"
                self.message_until = now + 2
                self.strip_mode = False
                self.strip_photos = []
                return

            self.flash_until = now + 0.15
            self.message = "PHOTO SAVED!"
            self.message_until = now + 2

            if self.strip_mode:

                self.strip_photos.append(
                    frame.copy()
                )

                if len(self.strip_photos) < self.strip_count:

                    self.capture_at = (
                        time.monotonic()
                        + self.strip_countdown
                    )

                else:

                    strip = create_photo_strip(
                        self.strip_photos
                    )

                    timestamp = datetime.now().strftime(
                        "%Y%m%d_%H%M%S_%f"
                    )

                    path = PHOTO_DIR / (
                        f"Lumen_Strip_{timestamp}.jpg"
                    )

                    success = cv2.imwrite(
                        str(path), strip,
                        [cv2.IMWRITE_JPEG_QUALITY, 98]
                    )

                    self.strip_mode = False
                    self.strip_photos = []

                    if success:

                        self.message = "PHOTO STRIP SAVED!"
                        print(f"Strip saved: {path}")

                        # Display completed strip
                        preview = cv2.resize(
                            strip,
                            (0, 0),
                            fx=0.45,
                            fy=0.45
                        )

                        cv2.imshow(
                            "Lumen - Photo Strip",
                            preview
                        )

                    else:
                        self.message = "STRIP SAVE FAILED"


    def open_gallery(self):

        os.startfile(str(PHOTO_DIR))


    def preview_latest(self):

        photos = list(PHOTO_DIR.glob("*.jpg"))

        if not photos:
            self.message = "NO PHOTOS YET"
            self.message_until = time.monotonic() + 2
            return

        latest = max(
            photos,
            key=lambda path: path.stat().st_mtime
        )

        image = cv2.imread(str(latest))

        if image is None:
            return

        height, width = image.shape[:2]

        # Fit preview within 900 x 800 pixels
        scale = min(
            900 / width,
            800 / height,
            1.0
        )

        preview = cv2.resize(
            image,
            (int(width * scale),
             int(height * scale)),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow(
            "Lumen - Photo Preview",
            preview
        )

 
    def draw(self, frame):

        now = time.monotonic()
        height, width = frame.shape[:2]

        font = cv2.FONT_HERSHEY_SIMPLEX

        WHITE = (255, 255, 255)
        GREEN = (0, 255, 0)
        YELLOW = (0, 255, 255)

        def centered_text(text, y, size,
                          colour=WHITE, thickness=2):

            (tw, th), _ = cv2.getTextSize(
                text, font, size, thickness
            )

            cv2.putText(
                frame,
                text,
                ((width - tw) // 2, y),
                font,
                size,
                colour,
                thickness,
                cv2.LINE_AA
            )

        # Camera flash
        if now < self.flash_until:

            white = np.full_like(frame, 255)

            return cv2.addWeighted(
                frame, 0.25,
                white, 0.75,
                0
            )

        # Photo strip progress
        if self.strip_mode:

            photo_number = len(self.strip_photos) + 1

            centered_text(
                f"PHOTO {photo_number} / {self.strip_count}",
                50,
                1.2,
                WHITE,
                2
            )

            # Progress indicators
            bar_width = 40
            gap = 10

            total_width = (
                self.strip_count * bar_width
                + (self.strip_count - 1) * gap
            )

            start_x = (width - total_width) // 2

            for i in range(self.strip_count):

                x = start_x + i * (bar_width + gap)

                if i < len(self.strip_photos):
                    colour = GREEN

                elif i == len(self.strip_photos):
                    colour = WHITE

                else:
                    colour = (120, 120, 120)

                cv2.rectangle(
                    frame,
                    (x, 65),
                    (x + bar_width, 72),
                    colour,
                    -1
                )

        # Countdown
        if self.counting:

            remaining = max(
                1,
                math.ceil(self.capture_at - now)
            )

            colour = (
                YELLOW if remaining <= 2
                else WHITE
            )

            centered_text(
                str(remaining),
                height // 2 + 45,
                4.0,
                colour,
                5
            )

            # Pose instructions
            if remaining > 2:

                centered_text(
                    "GET READY!",
                    height - 90,
                    0.9,
                    WHITE,
                    2
                )

            else:

                centered_text(
                    "HOLD YOUR POSE!",
                    height - 90,
                    0.9,
                    YELLOW,
                    2
                )

        # Capture confirmation
        if now < self.message_until:

            centered_text(
                self.message,
                height - 45,
                0.7,
                GREEN,
                1
            )

        return frame


        # Countdown
        if self.counting:

            remaining = max(
                1,
                math.ceil(self.capture_at - now)
            )

            text = str(remaining)

            font = cv2.FONT_HERSHEY_SIMPLEX
            size = 4
            thickness = 5

            (tw, th), _ = cv2.getTextSize(
                text, font, size, thickness
            )

            cv2.putText(
                frame,
                text,
                (
                    (width - tw) // 2,
                    (height + th) // 2
                ),
                font,
                size,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

        
        if self.strip_mode:

            photo_number = len(self.strip_photos) + 1

            cv2.putText(
                frame,
                f"PHOTO {photo_number}/{self.strip_count}",
                (20, height - 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        
        # Capture confirmation
        if now < self.message_until:

            cv2.putText(
                frame,
                self.message,
                (20, height - 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        return frame
