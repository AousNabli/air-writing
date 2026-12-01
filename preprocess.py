import json
from pathlib import Path

import cv2
import numpy as np

RAW_FILE = Path("data/raw/samples.jsonl")
OUT_FILE = Path("data/processed/dataset.npz")
PREVIEW_FILE = Path("data/processed/preview.png")

HIRES = 140       # résolution de rendu intermédiaire
MARGIN = 20       # marge autour de la lettre (en pixels HIRES)
THICKNESS = 8     # épaisseur du trait (en pixels HIRES)
FINAL = 28        # taille finale de l'image


def load_samples(path=RAW_FILE):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def strokes_to_image(strokes, size=FINAL):
    """Convertit une liste de traits (listes de points) en image size×size."""
    pts = np.array([p for stroke in strokes for p in stroke], dtype=np.float32)
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    extent = max(float((maxs - mins).max()), 1e-6)

    scale = (HIRES - 2 * MARGIN) / extent
    center = (mins + maxs) / 2

    img = np.zeros((HIRES, HIRES), dtype=np.uint8)
    for stroke in strokes:
        xy = (np.array(stroke, dtype=np.float32) - center) * scale + HIRES / 2
        xy = xy.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [xy], isClosed=False, color=255,
                      thickness=THICKNESS, lineType=cv2.LINE_AA)

    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def build_dataset():
    samples = load_samples()
    X = np.stack([strokes_to_image(s["strokes"]) for s in samples])
    y = np.array([s["label"] for s in samples])

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_FILE, X=X, y=y)
    return X, y


def save_preview(X, y, per_label=10, scale=3):
    """Mosaïque : une ligne par lettre, les premiers exemples en colonnes."""
    rows = []
    for label in sorted(set(y)):
        imgs = X[y == label][:per_label]
        row = np.hstack([cv2.resize(i, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_NEAREST) for i in imgs])
        rows.append(row)
    cv2.imwrite(str(PREVIEW_FILE), np.vstack(rows))


if __name__ == "__main__":
    X, y = build_dataset()
    save_preview(X, y)
    print(f"X: {X.shape}, y: {y.shape}, valeurs: {X.min()} à {X.max()}")
    print(f"Aperçu : {PREVIEW_FILE}")