
import time


class GestureStabiliser:

    def __init__(self, hold_time=0.12,
                 unknown_timeout=0.25):

        self.hold_time = hold_time
        self.unknown_timeout = unknown_timeout
        self.history = {}

    def update(self, hand, gesture):

        now = time.monotonic()

        if hand not in self.history:

            self.history[hand] = {
                "stable": gesture,
                "candidate": gesture,
                "since": now,
                "last_valid": now
            }

            return gesture

        state = self.history[hand]

        # Temporarily tolerate unknown gestures
        if gesture == "UNKNOWN":

            state["candidate"] = gesture
            state["since"] = now

            if (
                now - state["last_valid"]
                < self.unknown_timeout
            ):
                return state["stable"]

            state["stable"] = "UNKNOWN"
            return "UNKNOWN"

        state["last_valid"] = now

        # Detect a potential new gesture
        if gesture != state["candidate"]:

            state["candidate"] = gesture
            state["since"] = now

        # Confirm the new gesture
        if now - state["since"] >= self.hold_time:

            state["stable"] = gesture

        return state["stable"]

    def remove_missing(self, visible_hands):

        for hand in list(self.history):

            if hand not in visible_hands:
                del self.history[hand]
