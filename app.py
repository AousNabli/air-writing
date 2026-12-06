import time

import cv2
import joblib

from canvas import Canvas
from hand_tracker import INDEX_TIP, HandTracker, is_writing
from preprocess import strokes_to_image

MODEL_FILE = "models/letter_classifier.joblib"
PAUSE_SECONDS = 1.2   # pause qui déclenche la prédiction d'une lettre
FINISH_HOLD = 1.5     # main ouverte maintenue pour terminer le mot
FONT = cv2.FONT_HERSHEY_SIMPLEX


def is_open_hand(hand):
    """Vrai si les 4 doigts sont tendus (main ouverte)."""
    return all(
        hand[tip].y < hand[pip].y
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )


def predict_letter(model, canvas, h):
    strokes = [
        [(x / h, y / h) for x, y in stroke]
        for stroke in canvas.strokes
        if len(stroke) >= 5
    ]
    if not strokes:
        return None
    img = strokes_to_image(strokes)
    probs = model.predict_proba(img.reshape(1, -1) / 255.0)[0]
    best = probs.argmax()
    return model.classes_[best], float(probs[best]), img


def draw_final_word(frame, word, w, h):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h // 3), (w, 2 * h // 3), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    (tw, _), _ = cv2.getTextSize(word, FONT, 1, 6)
    scale = min(4.0, 0.85 * w / tw)
    thickness = max(2, int(scale * 3))
    (tw, th), _ = cv2.getTextSize(word, FONT, scale, thickness)
    cv2.putText(frame, word, ((w - tw) // 2, (h + th) // 2),
                FONT, scale, (0, 255, 0), thickness)
    cv2.putText(frame, "MOT FINAL", (20, h // 3 + 35), FONT, 0.9, (255, 255, 255), 2)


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
    result = None        # (lettre, confiance, image 28x28) de la dernière prédiction
    word = ""
    final = False
    open_since = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.time()

        hand = tracker.detect(frame)
        writing = False
        hand_open = False

        if hand:
            tip = hand[INDEX_TIP]
            x, y = tip.x * w, tip.y * h
            writing = is_writing(hand)
            hand_open = is_open_hand(hand)

            if writing:
                if final:  # on repart sur un nouveau mot
                    word, final = "", False
                    canvas.clear()
                    result = None
                if result is not None:  # nouveau tracé après une lettre reconnue
                    canvas.clear()
                    result = None
                canvas.add_point(x, y)
                last_write_time = now
            else:
                canvas.end_stroke()

            color = (0, 255, 0) if writing else (0, 0, 255)
            cv2.circle(frame, (int(x), int(y)), 10, color, -1)
        else:
            canvas.end_stroke()

        # 1) prédiction d'une lettre après une pause
        pending = result is None and bool(canvas.strokes)
        if (pending and not writing and last_write_time is not None
                and now - last_write_time > PAUSE_SECONDS):
            result = predict_letter(model, canvas, h)
            if result:
                word += result[0]
            else:
                canvas.clear()

        # 2) fin du mot : main ouverte maintenue
        pending = result is None and bool(canvas.strokes)
        if hand_open and word and not final and not pending:
            if open_since is None:
                open_since = now
            elif now - open_since > FINISH_HOLD:
                final = True
                canvas.clear()
                result = None
                open_since = None
        else:
            open_since = None

        # affichage
        canvas.overlay(frame)

        if final:
            draw_final_word(frame, word, w, h)
        else:
            if result:
                letter, conf, img = result
                cv2.putText(frame, f"{letter}  ({conf:.0%})", (20, 70),
                            FONT, 2, (0, 255, 0), 4)
                thumb = cv2.cvtColor(
                    cv2.resize(img, (112, 112), interpolation=cv2.INTER_NEAREST),
                    cv2.COLOR_GRAY2BGR)
                frame[10:122, w - 122:w - 10] = thumb
            else:
                status = "ECRITURE" if writing else "PAUSE"
                cv2.putText(frame, status, (20, 40), FONT, 1,
                            (0, 255, 0) if writing else (0, 0, 255), 2)

            if open_since is not None:  # barre de progression "terminer"
                ratio = min(1.0, (now - open_since) / FINISH_HOLD)
                cv2.putText(frame, "Terminer...", (20, h - 85), FONT, 0.7, (0, 255, 255), 2)
                cv2.rectangle(frame, (20, h - 75), (20 + int(300 * ratio), h - 60),
                              (0, 255, 255), -1)

            if word:
                cv2.putText(frame, f"Mot : {word}", (20, h - 20), FONT, 1.3, (255, 255, 255), 3)

        cv2.imshow("Air Writing", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas.clear()
            result, word, final, open_since = None, "", False, None
        elif key == ord("b"):
            word = word[:-1]
            canvas.clear()
            result, final = None, False
        elif key == 13 and word:  # Entrée
            final = True
            canvas.clear()
            result = None

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()