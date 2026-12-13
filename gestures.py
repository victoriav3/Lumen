
import numpy as np


FINGER_NAMES = [
    "Thumb",
    "Index",
    "Middle",
    "Ring",
    "Pinky"
]


# Finger combinations and their gesture names
GESTURES = {
    (0, 0, 0, 0, 0): "FIST",
    (0, 1, 0, 0, 0): "POINT",
    (0, 0, 1, 0, 0): "MIDDLE FINGER",
    (0, 1, 1, 0, 0): "PEACE",
    (0, 1, 0, 0, 1): "ROCK",
    (1, 1, 0, 0, 1): "LOVE",
    (1, 0, 0, 0, 1): "SHAKA",
    (1, 1, 1, 1, 1): "OPEN PALM",
    (1, 1, 0, 0, 0): "L SHAPE",
}


def landmark_array(landmarks):
    return np.array([
        [lm.x, lm.y, lm.z]
        for lm in landmarks
    ])


def distance(a, b):
    return np.linalg.norm(a - b)


def joint_angle(a, b, c):
    # Calculate angle ABC
    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )

    if denominator < 1e-8:
        return 0.0

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def get_finger_states(landmarks):
    points = landmark_array(landmarks)

    states = []

    # Use palm size as a reference
    palm_size = distance(points[0], points[9])

    # -------------------------
    # Thumb
    # -------------------------

    thumb_angle = joint_angle(
        points[2],
        points[3],
        points[4]
    )

    thumb_distance = distance(
        points[4],
        points[5]
    )

    thumb_middle_distance = distance(
        points[4],
        points[9]
    )

    thumb_extended = (
        thumb_angle > 140
        and thumb_distance > palm_size * 0.50
        and thumb_middle_distance > palm_size * 0.85
    )

    states.append(int(thumb_extended))

    # -------------------------
    # Other four fingers
    # -------------------------

    fingers = [
        (5, 6, 7, 8),       # Index
        (9, 10, 11, 12),    # Middle
        (13, 14, 15, 16),   # Ring
        (17, 18, 19, 20)    # Pinky
    ]

    for mcp, pip, dip, tip in fingers:

        pip_angle = joint_angle(
            points[mcp],
            points[pip],
            points[dip]
        )

        dip_angle = joint_angle(
            points[pip],
            points[dip],
            points[tip]
        )

        extended = (
            pip_angle > 140
            and dip_angle > 130
            and distance(points[tip], points[mcp])
            > distance(points[pip], points[mcp]) * 1.25
        )

        states.append(int(extended))

    return tuple(states)


def recognise_gesture(
    landmarks,
    screen_landmarks=None
):
    points = landmark_array(landmarks)

    states = get_finger_states(landmarks)

    palm_size = distance(points[0], points[9])

    # Prioritise middle finger gesture
    if states == (0, 0, 1, 0, 0):
        return "MIDDLE FINGER", states

    # -------------------------
    # OK gesture
    # -------------------------

    thumb_index_distance = distance(
        points[4], points[8]
    )

    index_angle = joint_angle(
        points[5],
        points[6],
        points[7]
    )

    # Check that the thumb and index form a loop
    loop_size = distance(
        points[3], points[6]
    )

    if (
        thumb_index_distance < palm_size * 0.45
        and index_angle < 165
        and loop_size > palm_size * 0.30
    ):
        return "OK", states

    # -------------------------
    # Thumbs up
    # -------------------------

    if states == (1, 0, 0, 0, 0):

        screen = landmark_array(
            screen_landmarks
            if screen_landmarks is not None
            else landmarks
        )

        thumb_direction = screen[4] - screen[2]

        # Negative y means upwards on screen
        if (
            thumb_direction[1]
            < -abs(thumb_direction[0])
        ):
            return "THUMBS UP", states

        return "THUMB", states

    # -------------------------
    # SHAKA gesture
    # -------------------------

    if states[1:] == (0, 0, 0, 1):

        thumb_spread = distance(
            points[4], points[9]
        )

        if thumb_spread > palm_size * 0.65:
            return "SHAKA", states

    # -------------------------
    # Standard finger gestures
    # -------------------------

    gesture = GESTURES.get(states, "UNKNOWN")

    return gesture, states
