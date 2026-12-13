
import cv2

from camera import open_camera, get_frame
from tracking import HandTracker
from gestures import recognise_gesture, FINGER_NAMES
from filters import apply_filter, GESTURE_FILTERS
from ui import draw_overlay, draw_text
from masks import create_panel, draw_panel_outline, portal
from stabiliser import GestureStabiliser
from photobooth import PhotoBooth


def main():

    tracker = HandTracker()
    stabiliser = GestureStabiliser()
    booth = PhotoBooth()

    camera = None

    active_filter = "NORMAL"

    show_tracking = True
    show_info = True

    try:
        camera = open_camera()

        while True:

            frame = get_frame(camera)

            if frame is None:
                break

            portal.update(frame)

            height, width = frame.shape[:2]

            # -------------------------
            # HAND TRACKING
            # -------------------------

            result = tracker.detect(frame)

            hand_count = len(
                result.hand_landmarks
            )

            hand_info = []
            polygon = None

            # -------------------------
            # GESTURE RECOGNITION
            # -------------------------

            for i, hand in enumerate(
                result.hand_landmarks
            ):

                world_hand = (
                    result.hand_world_landmarks[i]
                )

                gesture, states = recognise_gesture(
                    world_hand, hand
                )

                handedness = (
                    result.handedness[i][0]
                    .category_name
                )

                gesture = stabiliser.update(
                    handedness, gesture
                )

                raised = [
                    name
                    for name, state in zip(
                        FINGER_NAMES, states
                    )
                    if state
                ]

                hand_info.append({
                    "hand": handedness,
                    "gesture": gesture,
                    "states": states,
                    "raised": (
                        ", ".join(raised)
                        if raised else "None"
                    )
                })

            stabiliser.remove_missing(
                [info["hand"] for info in hand_info]
            )

            # -------------------------
            # FILTER MODE
            # -------------------------

            if hand_count == 0:

                mode = "NORMAL"
                active_filter = "NORMAL"
                output = frame.copy()

            elif hand_count == 1:

                mode = "GLOBAL FILTER"

                gesture = hand_info[0]["gesture"]

                if gesture in GESTURE_FILTERS:

                    active_filter = (
                        GESTURE_FILTERS[gesture]
                    )

                output = apply_filter(
                    frame, active_filter
                )

            else:

                mode = "LOCAL FILTER"

                output, active_filter, polygon = (
                    create_panel(
                        frame,
                        result.hand_landmarks,
                        hand_info
                    )
                )


            # -------------------------
            # PHOTO BOOTH
            # -------------------------


            # Preserve the global filter
            # during the countdown
            if (
                booth.counting
                and hand_count < 2
                and not booth.strip_mode
            ):

                active_filter = booth.locked_filter

                output = apply_filter(
                    frame, active_filter
                )

                mode = "PHOTO COUNTDOWN"

            # Save the clean filtered image
            booth.update(output)


            # -------------------------
            # DRAW HAND SKELETONS
            # -------------------------

            
            if show_tracking:

                draw_panel_outline(output, polygon)

                tracker.draw(output, result)

                for i, hand in enumerate(
                    result.hand_landmarks
                ):

                    wrist = hand[0]

                    x = int(wrist.x * width)
                    y = int(wrist.y * height)

                    info = hand_info[i]

                    label = (
                        f"{info['hand']}: "
                        f"{info['gesture']}"
                    )

                    draw_text(
                        output,
                        label,
                        max(10, min(width - 180, x - 60)),
                        max(15, min(height - 15, y + 25)),
                        size=0.5
                    )


            # -------------------------
            # DRAW WRIST LABELS
            # -------------------------

            for i, hand in enumerate(
                result.hand_landmarks
            ):

                wrist = hand[0]

                x = int(wrist.x * width)
                y = int(wrist.y * height)

                info = hand_info[i]

                label = (
                    f"{info['hand']}: "
                    f"{info['gesture']}"
                )

                draw_text(
                    output,
                    label,
                    max(10, min(width - 180, x - 60)),
                    max(15, min(height - 15, y + 25)),
                    size=0.5
                )

            # -------------------------
            # DRAW CAMERA OVERLAY
            # -------------------------

            if show_info:

                display = draw_overlay(
                    output,
                    hand_count,
                    mode,
                    active_filter,
                    hand_info
                )

            else:

                display = output

            # -------------------------
            # DISPLAY
            # -------------------------

            display = booth.draw(display)
            cv2.imshow("Lumen", display)


            key = cv2.waitKey(1) & 0xFF

            # Space: take photo
            if key == 32:

                capture_filter = (
                    active_filter
                    if hand_count < 2
                    else "NORMAL"
                )

                booth.start(capture_filter)

            # B: start photo strip
            elif key == ord("b"):
                booth.start_strip()
            
                        # G: open gallery
            elif key == ord("g"):
                booth.open_gallery()

            # P: preview latest photo
            elif key == ord("p"):
                booth.preview_latest()

            # H: toggle tracking graphics
            elif key == ord("h"):
                show_tracking = not show_tracking

            # I: toggle information
            elif key == ord("i"):
                show_info = not show_info
            
            # C: cancel countdown
            elif key == ord("c"):

                booth.cancel()

            # Q or Escape: quit
            elif key in (ord("q"), 27):

                break


    finally:

        if camera is not None:
            camera.release()

        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
