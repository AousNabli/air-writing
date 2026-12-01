import cv2

from canvas import Canvas
from hand_tracker import INDEX_TIP, HandTracker, is_writing


def main():
    cap = cv2.VideoCapture(0)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Impossible d'ouvrir la webcam")
    h, w, _ = frame.shape

    tracker = HandTracker()
    canvas = Canvas(w, h)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        hand = tracker.detect(frame)
        writing = False

        if hand:
            tip = hand[INDEX_TIP]
            x, y = tip.x * w, tip.y * h
            writing = is_writing(hand)

            if writing:
                canvas.add_point(x, y)
            else:
                canvas.end_stroke()

            color = (0, 255, 0) if writing else (0, 0, 255)
            cv2.circle(frame, (int(x), int(y)), 10, color, -1)
        else:
            canvas.end_stroke()

        canvas.overlay(frame)
        status = "ECRITURE" if writing else "PAUSE"
        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0) if writing else (0, 0, 255), 2)

        cv2.imshow("Air Writing", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            canvas.clear()

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()