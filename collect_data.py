import argparse
import json
from pathlib import Path

import cv2

from canvas import Canvas
from hand_tracker import INDEX_TIP, HandTracker, is_writing

DATA_FILE = Path("data/raw/samples.jsonl")


def count_samples():
    counts = {}
    if DATA_FILE.exists():
        with DATA_FILE.open(encoding="utf-8") as f:
            for line in f:
                label = json.loads(line)["label"]
                counts[label] = counts.get(label, 0) + 1
    return counts


def save_sample(label, canvas, h):
    strokes = [
        [(round(x / h, 4), round(y / h, 4)) for x, y in stroke]
        for stroke in canvas.strokes
        if len(stroke) >= 5
    ]
    if not strokes:
        return False
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DATA_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "strokes": strokes}) + "\n")
    return True


def next_label(letters, counts, per_letter):
    for letter in letters:
        if counts.get(letter, 0) < per_letter:
            return letter
    return None


def main():
    global DATA_FILE
    parser = argparse.ArgumentParser()
    parser.add_argument("--letters", default="ABCDE")
    parser.add_argument("--per-letter", type=int, default=50)
    parser.add_argument("--out", default="data/raw/samples.jsonl")
    args = parser.parse_args()
    DATA_FILE = Path(args.out)
    letters = args.letters.upper()

    cap = cv2.VideoCapture(0)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Impossible d'ouvrir la webcam")
    h, w, _ = frame.shape

    tracker = HandTracker()
    canvas = Canvas(w, h)
    counts = count_samples()
    message, message_frames = "", 0

    while True:
        label = next_label(letters, counts, args.per_letter)
        if label is None:
            print("Collecte terminée pour toutes les lettres demandées.")
            break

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

        cv2.putText(frame, f"Ecris : {label}  ({counts.get(label, 0)}/{args.per_letter})",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(frame, "ESPACE = sauver | c = effacer | q = quitter",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if message_frames > 0:
            cv2.putText(frame, message, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            message_frames -= 1

        cv2.imshow("Air Writing - collecte", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas.clear()
        elif key == 32:  # ESPACE
            canvas.end_stroke()
            if save_sample(label, canvas, h):
                counts[label] = counts.get(label, 0) + 1
                message = f"Sauvegarde : {label}"
            else:
                message = "Rien a sauvegarder"
            message_frames = 30
            canvas.clear()

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()