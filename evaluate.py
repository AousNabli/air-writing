import argparse
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from preprocess import load_samples, strokes_to_image

MODEL_FILE = "models/letter_classifier.joblib"


def wilson_interval(k, n, z=1.96):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test_file")
    args = parser.parse_args()
    test_file = Path(args.test_file)
    out_file = Path("data/processed") / f"confusion_{test_file.stem}.png"

    model = joblib.load(MODEL_FILE)
    samples = load_samples(test_file)

    X = np.stack([strokes_to_image(s["strokes"]) for s in samples])
    X = X.reshape(len(X), -1) / 255.0
    y_true = np.array([s["label"] for s in samples])
    y_pred = model.predict(X)

    correct = int((y_true == y_pred).sum())
    n = len(y_true)
    low, high = wilson_interval(correct, n)

    print(f"Échantillons de test : {n}")
    print(f"Accuracy : {correct}/{n} = {correct / n:.3f}")
    print(f"Intervalle de confiance 95 % : {low:.3f} à {high:.3f}\n")
    print(classification_report(y_true, y_pred, digits=2))

    errors = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    if errors:
        print("Confusions (vrai → prédit) :")
        for (t, p), c in errors.most_common(15):
            print(f"  {t} → {p} : {c}")

    fig, ax = plt.subplots(figsize=(11, 11))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=ax, normalize="true", include_values=False,
        cmap="Blues", colorbar=True,
    )
    ax.set_title(f"Matrice de confusion - {test_file.name}")
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    print(f"\nMatrice de confusion : {out_file}")


if __name__ == "__main__":
    main()