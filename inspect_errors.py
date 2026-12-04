from pathlib import Path

import cv2
import joblib
import numpy as np

from preprocess import load_samples, strokes_to_image

MODEL_FILE = "models/letter_classifier.joblib"
TEST_FILE = Path("data/test/samples_test.jsonl")
OUT_FILE = Path("data/processed/errors.png")
SCALE = 5


def main():
    model = joblib.load(MODEL_FILE)
    samples = load_samples(TEST_FILE)

    tiles = []
    for i, s in enumerate(samples):
        img = strokes_to_image(s["strokes"])
        pred = model.predict(img.reshape(1, -1) / 255.0)[0]
        if pred != s["label"]:
            big = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
            tile = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
            cv2.putText(tile, f"{s['label']} -> {pred}", (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(tile, f"#{i}  {len(s['strokes'])} trait(s)", (5, tile.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(tile)

    if not tiles:
        print("Aucune erreur.")
        return
    cv2.imwrite(str(OUT_FILE), np.hstack(tiles))
    print(f"{len(tiles)} erreurs sauvegardées dans {OUT_FILE}")


if __name__ == "__main__":
    main()