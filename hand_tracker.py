"""
hand_tracker.py

Wraps MediaPipe's Hands solution and adds finger-counting logic on top
of the 21 landmarks it returns per hand.
"""

import mediapipe as mp


class HandTracker:
    # Landmark indices for each fingertip (thumb, index, middle, ring, pinky)
    TIP_IDS = [4, 8, 12, 16, 20]

    def __init__(self, max_hands=2, detection_confidence=0.7, tracking_confidence=0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

    def process(self, frame_rgb):
        """Run detection on an RGB frame. Returns the MediaPipe results object."""
        return self.hands.process(frame_rgb)

    def draw_landmarks(self, frame_bgr, hand_landmarks):
        """Draw the skeleton overlay for one detected hand onto the frame."""
        self.mp_draw.draw_landmarks(
            frame_bgr,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.mp_styles.get_default_hand_landmarks_style(),
            self.mp_styles.get_default_hand_connections_style(),
        )

    def count_fingers(self, hand_landmarks, handedness_label):
        """
        Given one hand's landmarks, return a list of 5 booleans
        (thumb, index, middle, ring, pinky) indicating whether each
        finger is extended ("up").

        handedness_label: "Left" or "Right" as reported by MediaPipe.
        Note: MediaPipe's label is from the camera's point of view, which
        is mirrored relative to the user when using a front-facing webcam
        (i.e. what MediaPipe calls "Left" is usually the user's right hand
        as seen in a mirrored preview). We only use it to decide which
        direction counts as "thumb extended".
        """
        lm = hand_landmarks.landmark
        fingers_up = []

        # Thumb: compare x-coordinates of tip vs the joint below it.
        # Direction flips depending on which hand it is.
        if handedness_label == "Right":
            fingers_up.append(lm[self.TIP_IDS[0]].x < lm[self.TIP_IDS[0] - 1].x)
        else:
            fingers_up.append(lm[self.TIP_IDS[0]].x > lm[self.TIP_IDS[0] - 1].x)

        # Other four fingers: tip above (smaller y) its PIP joint = extended.
        for tip_id in self.TIP_IDS[1:]:
            fingers_up.append(lm[tip_id].y < lm[tip_id - 2].y)

        return fingers_up

    def close(self):
        self.hands.close()
