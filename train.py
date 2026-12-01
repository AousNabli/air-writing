from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

DATASET = Path("data/processed/dataset.npz")
MODEL_FILE = Path("models/letter_classifier.joblib")
CONFUSION_FILE = Path("data/processed/confusion_matrix.png")


def main():
    data = np.load(DATASET)
    X = data["X"].reshape(len(data["X"]), -1) / 255.0
    y = data["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
        "Régression logistique": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "SVM (RBF)": SVC(C=10, gamma="scale"),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    print("Validation croisée (5 plis) sur le jeu d'entraînement :")
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv)
        results[name] = scores.mean()
        print(f"  {name:<22} {scores.mean():.3f} ± {scores.std():.3f}")

    best_name = max(results, key=results.get)
    best = models[best_name]
    best.fit(X_train, y_train)
    y_pred = best.predict(X_test)

    print(f"\nMeilleur modèle : {best_name}")
    print(f"Accuracy sur le test : {(y_pred == y_test).mean():.3f}\n")
    print(classification_report(y_test, y_pred))

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"Matrice de confusion - {best_name}")
    fig.savefig(CONFUSION_FILE, dpi=150, bbox_inches="tight")

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_FILE)
    print(f"Modèle sauvegardé : {MODEL_FILE}")
    print(f"Matrice de confusion : {CONFUSION_FILE}")


if __name__ == "__main__":
    main()