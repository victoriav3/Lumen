
import cv2


def open_camera():
    camera = cv2.VideoCapture(0)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not camera.isOpened():
        raise RuntimeError("Could not open camera.")

    return camera


def get_frame(camera):
    success, frame = camera.read()

    if not success:
        return None

    # Mirror the camera like a selfie camera
    frame = cv2.flip(frame, 1)

    return frame
