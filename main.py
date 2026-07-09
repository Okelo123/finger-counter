"""
main.py

Finger-counting CV app: opens the webcam, detects hand(s), and displays
how many fingers are raised in real time (0-10 across two hands).

Controls:
  q  - quit
  s  - save a screenshot to the current folder
"""

import cv2
from collections import deque

from hand_tracker import HandTracker

# Smooth the displayed count over the last N frames to avoid flicker
SMOOTHING_WINDOW = 5


def most_common(values):
    return max(set(values), key=values.count)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check that it's connected and not in use.")
        return

    tracker = HandTracker(max_hands=2)
    recent_counts = deque(maxlen=SMOOTHING_WINDOW)

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read frame from webcam.")
            break

        # Mirror the frame so it behaves like a selfie camera / mirror
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = tracker.process(frame_rgb)

        total_fingers = 0

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                label = handedness.classification[0].label  # "Left" or "Right"
                tracker.draw_landmarks(frame, hand_landmarks)

                fingers_up = tracker.count_fingers(hand_landmarks, label)
                total_fingers += sum(fingers_up)

        recent_counts.append(total_fingers)
        stable_count = most_common(list(recent_counts))

        # Display the count, large and centered at the top
        cv2.rectangle(frame, (0, 0), (140, 100), (30, 30, 30), -1)
        cv2.putText(
            frame,
            str(stable_count),
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.5,
            (0, 255, 0),
            5,
        )
        cv2.putText(
            frame,
            "q: quit  s: screenshot",
            (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        cv2.imshow("Finger Counter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            cv2.imwrite("screenshot.png", frame)
            print("Saved screenshot.png")

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()


if __name__ == "__main__":
    main()
