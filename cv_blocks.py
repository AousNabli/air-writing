import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.svm import SVC

data = np.load("data/processed/dataset.npz")
X = data["X"].reshape(len(data["X"]), -1) / 255.0
y = data["y"]

# rang de chaque échantillon dans sa lettre (= ordre de collecte)
rank = np.zeros(len(y), dtype=int)
counts = {}
for i, label in enumerate(y):
    rank[i] = counts.get(label, 0)
    counts[label] = rank[i] + 1

groups = rank // 10  # 5 blocs de 10 échantillons consécutifs par lettre

scores = cross_val_score(SVC(C=10, gamma="scale"), X, y, groups=groups, cv=GroupKFold(n_splits=5))
print("Score par bloc :", np.round(scores, 3))
print(f"Moyenne : {scores.mean():.3f}")