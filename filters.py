
import cv2
import numpy as np


GESTURE_FILTERS = {
    "POINT": "VINTAGE",
    "PEACE": "MONOCHROME",
    "ROCK": "GLITCH",
    "LOVE": "PINK",
    "SHAKA": "PSYCHEDELIC",
    "OPEN PALM": "THERMAL",
    "MIDDLE FINGER": "PIXELATE",
    "OK": "FISHEYE",
    "L SHAPE": "NEGATIVE",
    "FIST": "NORMAL",
}


def apply_filter(frame, filter_name):

    # NORMAL
    if filter_name == "NORMAL":
        return frame.copy()

    # VINTAGE
    elif filter_name == "VINTAGE":

        matrix = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ], dtype=np.float32)

        return cv2.transform(frame, matrix)

    # BLACK AND WHITE
    elif filter_name == "MONOCHROME":

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        return cv2.cvtColor(
            gray, cv2.COLOR_GRAY2BGR
        )

    # NEGATIVE
    elif filter_name == "NEGATIVE":

        return cv2.bitwise_not(frame)

    # PINK TINT
    elif filter_name == "PINK":

        tint = np.full_like(
            frame, (180, 80, 255)
        )

        return cv2.addWeighted(
            frame, 0.70,
            tint, 0.30,
            0
        )

    # PSYCHEDELIC
    elif filter_name == "PSYCHEDELIC":

        hsv = cv2.cvtColor(
            frame, cv2.COLOR_BGR2HSV
        )

        hsv[:, :, 0] = (
            (hsv[:, :, 0].astype(np.int16) + 80)
            % 180
        ).astype(np.uint8)

        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1].astype(np.float32) * 2,
            0, 255
        ).astype(np.uint8)

        return cv2.cvtColor(
            hsv, cv2.COLOR_HSV2BGR
        )

    # THERMAL
    elif filter_name == "THERMAL":

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        return cv2.applyColorMap(
            gray, cv2.COLORMAP_JET
        )

    # PIXELATE
    elif filter_name == "PIXELATE":

        height, width = frame.shape[:2]

        small = cv2.resize(
            frame,
            (max(1, width // 20),
             max(1, height // 20)),
            interpolation=cv2.INTER_LINEAR
        )

        return cv2.resize(
            small,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    # RGB GLITCH
    elif filter_name == "GLITCH":

        blue, green, red = cv2.split(frame)

        blue = np.roll(blue, 15, axis=1)
        red = np.roll(red, -15, axis=1)

        return cv2.merge(
            (blue, green, red)
        )

    
    # FISHEYE
    elif filter_name == "FISHEYE":

        height, width = frame.shape[:2]

        y, x = np.indices(
            (height, width), dtype=np.float32
        )

        cx = width / 2
        cy = height / 2

        nx = (x - cx) / cx
        ny = (y - cy) / cy

        radius = np.sqrt(nx**2 + ny**2)

        strength = 0.8

        distortion = (
            (1 + strength * radius**2)
            / (1 + strength)
        )

        map_x = cx + nx * distortion * cx
        map_y = cy + ny * distortion * cy

        return cv2.remap(
            frame,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )


    return frame.copy()


def magnify_region(frame, center, radius):

    height, width = frame.shape[:2]

    cx, cy = center
    radius = max(1, int(radius))

    # Only process the area around the lens
    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)

    x2 = min(width, cx + radius + 1)
    y2 = min(height, cy + radius + 1)

    output = frame.copy()

    if x1 >= x2 or y1 >= y2:
        return output

    y, x = np.mgrid[y1:y2, x1:x2]

    dx = (x - cx).astype(np.float32)
    dy = (y - cy).astype(np.float32)

    distance = np.sqrt(dx**2 + dy**2)

    r = np.clip(distance / radius, 0, 1)

    # Lower value = stronger magnification
    strength = 0.35

    factor = strength + (1 - strength) * r**2

    map_x = cx + dx * factor
    map_y = cy + dy * factor

    distorted = cv2.remap(
        frame,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )

    mask = distance <= radius

    region = output[y1:y2, x1:x2]
    region[mask] = distorted[mask]

    return output
