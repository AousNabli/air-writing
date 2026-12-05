from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

DATASET = Path("data/processed/dataset.npz")
MODEL_FILE = Path("models/letter_classifier.joblib")
CONFUSION_FILE = Path("data/processed/confusion_matrix.png")


def main():
    data = np.load(DATASET)
    X = data["X"].reshape(len(data["X"]), -1) / 255.0
    y = data["y"]
    print(f"{len(y)} échantillons, {len(set(y))} lettres\n")

    models = {
        "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
        "Régression logistique": LogisticRegression(max_iter=3000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "SVM (RBF)": SVC(C=10, gamma="scale", probability=True),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    print("Validation croisée (5 plis) :")
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv)
        results[name] = scores.mean()
        print(f"  {name:<22} {scores.mean():.3f} ± {scores.std():.3f}")

    best_name = max(results, key=results.get)
    best = models[best_name]
    print(f"\nMeilleur modèle (CV) : {best_name}")

    # prédictions "hors-pli" : chaque échantillon prédit sans l'avoir vu à l'entraînement
    y_pred = cross_val_predict(best, X, y, cv=cv)
    print(f"Accuracy hors-pli : {(y_pred == y).mean():.3f}\n")
    print(classification_report(y, y_pred, digits=2))

    errors = Counter((t, p) for t, p in zip(y, y_pred) if t != p)
    print("Confusions les plus fréquentes (vrai → prédit) :")
    for (t, p), c in errors.most_common(12):
        print(f"  {t} → {p} : {c}")

    fig, ax = plt.subplots(figsize=(11, 11))
    ConfusionMatrixDisplay.from_predictions(
        y, y_pred, ax=ax, normalize="true", include_values=False,
        cmap="Blues", colorbar=True,
    )
    ax.set_title(f"Matrice de confusion (validation croisée) - {best_name}")
    fig.savefig(CONFUSION_FILE, dpi=150, bbox_inches="tight")

    # modèle final : entraîné sur toutes les données
    best.fit(X, y)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_FILE)
    print(f"\nModèle sauvegardé : {MODEL_FILE}")
    print(f"Matrice de confusion : {CONFUSION_FILE}")


if __name__ == "__main__":
    main()