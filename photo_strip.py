
import cv2
import numpy as np

from datetime import datetime


def create_photo_strip(photos):

    PHOTO_WIDTH = 600
    BORDER = 25
    GAP = 20
    FOOTER = 110

    resized = []

    for photo in photos:

        height, width = photo.shape[:2]

        new_height = int(
            height * PHOTO_WIDTH / width
        )

        image = cv2.resize(
            photo,
            (PHOTO_WIDTH, new_height),
            interpolation=cv2.INTER_AREA
        )

        resized.append(image)

    strip_width = PHOTO_WIDTH + BORDER * 2

    strip_height = (
        sum(img.shape[0] for img in resized)
        + BORDER * 2
        + GAP * (len(resized) - 1)
        + FOOTER
    )

    # White photo strip background
    strip = np.full(
        (strip_height, strip_width, 3),
        255,
        dtype=np.uint8
    )

    y = BORDER

    for image in resized:

        height = image.shape[0]

        strip[
            y:y + height,
            BORDER:BORDER + PHOTO_WIDTH
        ] = image

        y += height + GAP

    # Lumen branding
    font = cv2.FONT_HERSHEY_SIMPLEX

    title = "L U M E N"

    (tw, th), _ = cv2.getTextSize(
        title, font, 1.2, 2
    )

    cv2.putText(
        strip,
        title,
        ((strip_width - tw) // 2,
         strip_height - 65),
        font,
        1.2,
        (30, 30, 30),
        2,
        cv2.LINE_AA
    )

    # Date
    date = datetime.now().strftime(
        "%d %B %Y"
    )

    (tw, th), _ = cv2.getTextSize(
        date, font, 0.6, 1
    )

    cv2.putText(
        strip,
        date,
        ((strip_width - tw) // 2,
         strip_height - 30),
        font,
        0.6,
        (100, 100, 100),
        1,
        cv2.LINE_AA
    )

    return strip
