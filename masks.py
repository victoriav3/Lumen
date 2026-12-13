
import cv2
import numpy as np

from filters import apply_filter, magnify_region
from time_portal import TimePortal

portal = TimePortal(delay=3.0)


# Minimum region sizes
MIN_AREA = 500
MIN_RADIUS = 10


# -------------------------
# LANDMARK HELPERS
# -------------------------

def get_point(hand, index, width, height):

    landmark = hand[index]

    return np.array([
        landmark.x * width,
        landmark.y * height
    ], dtype=np.float32)


def get_points(hand, indices, width, height):

    return np.array([
        get_point(hand, i, width, height)
        for i in indices
    ], dtype=np.float32)


def palm_center(hand, width, height):

    points = get_points(
        hand,
        [0, 5, 9, 13, 17],
        width,
        height
    )

    return np.mean(points, axis=0)


# -------------------------
# POLYGON FILTER
# -------------------------

def polygon_filter(frame, points, filter_name):

    height, width = frame.shape[:2]

    points = np.array(
        points, dtype=np.int32
    )

    polygon = cv2.convexHull(points)

    if (
        len(polygon) < 3
        or cv2.contourArea(polygon) < MIN_AREA
    ):
        return frame.copy(), "NORMAL", None

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.fillConvexPoly(
        mask, polygon, 255
    )

    filtered = apply_filter(
        frame, filter_name
    )

    output = frame.copy()

    output[mask == 255] = (
        filtered[mask == 255]
    )

    outlines = [
        ("polygon", polygon)
    ]

    return output, filter_name, outlines


# -------------------------
# CIRCLE FILTER
# -------------------------

def circle_filter(
    frame, center, radius, filter_name
):

    height, width = frame.shape[:2]

    center = tuple(map(int, center))
    radius = int(radius)

    if radius < MIN_RADIUS:
        return frame.copy(), "NORMAL", None

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.circle(
        mask, center, radius, 255, -1
    )

    filtered = apply_filter(
        frame, filter_name
    )

    output = frame.copy()

    output[mask == 255] = (
        filtered[mask == 255]
    )

    outlines = [
        ("circle", (center, radius))
    ]

    return output, filter_name, outlines


# -------------------------
# OK LENS GEOMETRY
# -------------------------

def get_ok_lens(hand, width, height):

    # Follow the thumb and index finger loop
    points = get_points(
        hand,
        [2, 3, 4, 8, 7, 6, 5],
        width,
        height
    )

    hull = cv2.convexHull(points)

    area = cv2.contourArea(hull)

    if area < 50:
        return None

    moments = cv2.moments(hull)

    if moments["m00"] == 0:
        return None

    cx = int(
        moments["m10"] / moments["m00"]
    )

    cy = int(
        moments["m01"] / moments["m00"]
    )

    # Estimate radius from enclosed area
    radius = int(
        np.sqrt(area / np.pi) * 2.4
    )

    return (cx, cy), radius


# -------------------------
# MAIN TWO-HAND FILTER LOGIC
# -------------------------

def create_panel(frame, hands, hand_info):

    height, width = frame.shape[:2]

    if len(hands) != 2:
        return frame.copy(), "NORMAL", None

    gesture1 = hand_info[0]["gesture"]
    gesture2 = hand_info[1]["gesture"]

    hand1 = hands[0]
    hand2 = hands[1]

    # -------------------------
    # DOUBLE L: NEGATIVE
    # -------------------------

    if gesture1 == gesture2 == "L SHAPE":

        points1 = get_points(
            hand1, [4, 8], width, height
        )

        points2 = get_points(
            hand2, [4, 8], width, height
        )

        points = np.vstack(
            (points1, points2)
        )

        return polygon_filter(
            frame, points, "NEGATIVE"
        )

    # -------------------------
    # DOUBLE PALM: MONOCHROME
    # -------------------------

    elif gesture1 == gesture2 == "OPEN PALM":

        points1 = get_points(
            hand1, [0, 12], width, height
        )

        points2 = get_points(
            hand2, [0, 12], width, height
        )

        points = np.vstack(
            (points1, points2)
        )

        return polygon_filter(
            frame, points, "MONOCHROME"
        )

    # -------------------------
    # DOUBLE POINT: GLITCH
    # -------------------------

    elif gesture1 == gesture2 == "POINT":

        p1 = get_point(
            hand1, 8, width, height
        )

        p2 = get_point(
            hand2, 8, width, height
        )

        x1, y1 = p1
        x2, y2 = p2

        points = [
            (x1, y1),
            (x2, y1),
            (x2, y2),
            (x1, y2)
        ]

        return polygon_filter(
            frame, points, "GLITCH"
        )

    # -------------------------
    # DOUBLE FIST: PIXELATE
    # -------------------------

    elif gesture1 == gesture2 == "FIST":

        p1 = palm_center(
            hand1, width, height
        )

        p2 = palm_center(
            hand2, width, height
        )

        center = (p1 + p2) / 2

        radius = (
            np.linalg.norm(p1 - p2) / 2
        )

        return circle_filter(
            frame,
            center,
            radius,
            "PIXELATE"
        )

    # -------------------------
    # DOUBLE OK: FISHEYE GLASSES
    # -------------------------

    elif gesture1 == gesture2 == "OK":

        output = frame.copy()
        outlines = []

        for hand in hands:

            lens = get_ok_lens(
                hand, width, height
            )

            if lens is None:
                continue

            center, radius = lens

            if radius < MIN_RADIUS:
                continue

            output = magnify_region(
                output, center, radius
            )

            outlines.append(
                ("circle", (center, radius))
            )

        if not outlines:
            return frame.copy(), "NORMAL", None

        return (
            output,
            "FISHEYE GLASSES",
            outlines
        )


    # -------------------------
    # L + PALM: TIME PORTAL
    # -------------------------

    elif {gesture1, gesture2} == {"L SHAPE", "OPEN PALM"}:

        indices1 = (
            [4, 8] if gesture1 == "L SHAPE"
            else [0, 12]
        )

        indices2 = (
            [4, 8] if gesture2 == "L SHAPE"
            else [0, 12]
        )

        points1 = get_points(
            hand1, indices1, width, height
        )

        points2 = get_points(
            hand2, indices2, width, height
        )

        points = np.vstack(
            (points1, points2)
        ).astype(np.int32)

        polygon = cv2.convexHull(points)

        if (
            len(polygon) < 3
            or cv2.contourArea(polygon) < MIN_AREA
        ):
            return frame.copy(), "NORMAL", None

        mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        cv2.fillConvexPoly(
            mask, polygon, 255
        )

        past_frame = portal.get_frame(frame)

        output = frame.copy()

        output[mask == 255] = past_frame[mask == 255]

        return (
            output,
            "TIME PORTAL",
            [("polygon", polygon)]
        )


    # Unsupported combination
    return frame.copy(), "NORMAL", None


# -------------------------
# DRAW REGION OUTLINES
# -------------------------

def draw_panel_outline(frame, outlines):

    if outlines is None:
        return frame

    for shape, data in outlines:

        if shape == "polygon":

            cv2.polylines(
                frame,
                [data],
                True,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        elif shape == "circle":

            center, radius = data

            cv2.circle(
                frame,
                center,
                radius,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

    return frame
