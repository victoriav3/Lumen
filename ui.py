
import cv2
import textwrap


FONT = cv2.FONT_HERSHEY_SIMPLEX

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)

FONT_SIZE = 0.5
LINE_HEIGHT = 22
PANEL_WIDTH = 260
MARGIN = 20


def draw_text(frame, text, x, y,
              colour=WHITE, size=FONT_SIZE):

    cv2.putText(
        frame,
        text,
        (x, y),
        FONT,
        size,
        colour,
        1,
        cv2.LINE_AA
    )


def draw_overlay(
    frame,
    hand_count,
    mode,
    filter_name,
    hand_info
):

    height, width = frame.shape[:2]

    # -------------------------
    # LEFT: SYSTEM INFORMATION
    # -------------------------

    x = MARGIN
    y = 30

    draw_text(
        frame, "Lumen",
        x, y, GREEN, 0.85
    )

    y += 30

    draw_text(
        frame, f"Hands: {hand_count}",
        x, y
    )

    y += LINE_HEIGHT

    draw_text(
        frame, f"Mode: {mode}",
        x, y
    )

    y += LINE_HEIGHT

    draw_text(
        frame, f"Filter: {filter_name}",
        x, y, GREEN
    )

    # -------------------------
    # RIGHT: HAND INFORMATION
    # -------------------------

    x = max(MARGIN, width - PANEL_WIDTH)
    y = 30

    # Always display left hand before right hand
    sorted_hands = sorted(
        hand_info,
        key=lambda info: info["hand"]
    )

    for info in sorted_hands:

        draw_text(
            frame,
            f"{info['hand']}: {info['gesture']}",
            x, y, YELLOW
        )

        y += LINE_HEIGHT

        draw_text(
            frame,
            f"Fingers: {info['states']}",
            x, y
        )

        y += LINE_HEIGHT

        for line in textwrap.wrap(
            info["raised"], width=28
        ):

            draw_text(
                frame, line, x, y
            )

            y += LINE_HEIGHT

        y += 20

    # -------------------------
    # BOTTOM LEFT: CONTROLS
    # -------------------------

    draw_text(
        frame,
        "G: Gallery | P: Preview | H: Tracking | I: Info",
        MARGIN, height - 37
    )
    
    
    draw_text(
        frame, "SPACE: Photo | B: Strip | C: Cancel | Esc: Exit",
        MARGIN, height - 15
    )

    return frame
