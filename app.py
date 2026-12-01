import time

import cv2
import joblib

from canvas import Canvas
from hand_tracker import INDEX_TIP, HandTracker, is_writing
from preprocess import strokes_to_image

MODEL_FILE = "models/letter_classifier.joblib"
PAUSE_SECONDS = 1.2


def predict_letter(model, canvas, h):
    strokes = [
        [(x / h, y / h) for x, y in stroke]
        for stroke in canvas.strokes
        if len(stroke) >= 5
    ]
    if not strokes:
        return None
    img = strokes_to_image(strokes)
    features = (img.reshape(1, -1) / 255.0)
    probs = model.predict_proba(features)[0]
    best = probs.argmax()
    return model.classes_[best], float(probs[best]), img


def main():
    model = joblib.load(MODEL_FILE)

    cap = cv2.VideoCapture(0)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Impossible d'ouvrir la webcam")
    h, w, _ = frame.shape

    tracker = HandTracker()
    canvas = Canvas(w, h)

    last_write_time = None
    result = None  # (lettre, confiance, image 28x28)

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
                if result is not None:  # nouveau tracé après un résultat
                    canvas.clear()
                    result = None
                canvas.add_point(x, y)
                last_write_time = time.time()
            else:
                canvas.end_stroke()
            color = (0, 255, 0) if writing else (0, 0, 255)
            cv2.circle(frame, (int(x), int(y)), 10, color, -1)
        else:
            canvas.end_stroke()

        # prédiction après une pause
        if (
            result is None
            and not writing
            and last_write_time is not None
            and canvas.strokes
            and time.time() - last_write_time > PAUSE_SECONDS
        ):
            result = predict_letter(model, canvas, h)

        canvas.overlay(frame)

        if result:
            letter, conf, img = result
            cv2.putText(frame, f"{letter}  ({conf:.0%})", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
            thumb = cv2.cvtColor(cv2.resize(img, (112, 112), interpolation=cv2.INTER_NEAREST),
                                 cv2.COLOR_GRAY2BGR)
            frame[10:122, w - 122:w - 10] = thumb
        else:
            status = "ECRITURE" if writing else "PAUSE"
            cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0) if writing else (0, 0, 255), 2)

        cv2.imshow("Air Writing", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            canvas.clear()
            result = None

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()