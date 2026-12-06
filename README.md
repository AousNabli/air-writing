# Air Writing

Écrire des lettres dans l'air avec l'index et une webcam, reconnues en temps réel par un modèle d'apprentissage automatique.

![Démo](assets/demo.gif)

> Projet personnel de vision par ordinateur. Prototype : la reconnaissance varie selon le tracé et les conditions de capture (voir « Limites »).

## Principe

```
Webcam → OpenCV → MediaPipe HandLandmarker (bout de l'index)
      → tracé (index levé = écriture, poing = pause)
      → normalisation (recadrage, centrage) → image 28×28
      → SVM (scikit-learn) → lettre + confiance
```

## Technologies

- Python, OpenCV (capture vidéo, rendu)
- MediaPipe HandLandmarker (suivi de la main, 21 points)
- scikit-learn (classification : KNN, régression logistique, Random Forest, SVM)

## Installation

Testé avec Python 3.13 sous Windows.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
python download_model.py          # modèle de suivi de main
python preprocess.py              # données brutes -> images 28x28
python train.py                   # entraînement + évaluation
python app.py                     # démo temps réel
```

## Utilisation

| Geste / touche | Action |
|---|---|
| Index levé, autres doigts repliés | Écrire |
| Poing | Pause entre les lettres, la lettre est reconnue après 1,2 s |
| Main ouverte tenue 1,5 s (ou `Entrée`) | Affiche le mot final |
| `b` | Supprime la dernière lettre |
| `c` | Efface tout |
| `q` | Quitter |

## Données

- 26 lettres majuscules, 50 exemples par lettre (1 300 échantillons), collectés par moi-même avec `collect_data.py`
- Format : traits bruts (suites de points), dans `data/raw/samples.jsonl`
- Les traits sont convertis en images 28×28 centrées, indépendantes de la taille et de la position

## Résultats

| Évaluation | Protocole | Accuracy |
|---|---|---|
| Validation croisée 5 plis | Échantillons mélangés | 96,1 % (SVM) |
| Validation croisée par blocs | Blocs consécutifs de 10 retenus pour le test | 95,2 % |
| Session de test séparée | 26 × 20 échantillons, autre jour, conditions modifiées | **XX,X %** (IC 95 % : XX,X à XX,X) |

Comparaison des modèles (CV 5 plis) : KNN 91,8 %, régression logistique 93,8 %, Random Forest 93,5 %, SVM 96,1 %. L'écart entre modèles est faible au regard de la dispersion (± 1 à 2 points).

Confusions les plus fréquentes : H/N, O/D/Q, A/M.

![Matrice de confusion](assets/confusion_final.png)

## Limites

- Un seul utilisateur pour la collecte, une seule webcam : la généralisation à d'autres écritures n'est pas démontrée
- Majuscules uniquement, un seul trait de caméra, bonne luminosité recommandée
- Le classifieur est « fermé » : il répond toujours par une des 26 lettres, même pour un gribouillis
- Le modèle voit l'image finale, pas l'ordre ni le sens du tracé

## Pistes d'amélioration

- Features de trajectoire (sens, point de départ)
- Augmentation de données
- Collecte multi-utilisateurs
- Seuil de confiance (afficher « ? » si incertain)

## Structure

| Fichier | Rôle |
|---|---|
| `hand_tracker.py` | Suivi de la main, détection du geste d'écriture |
| `canvas.py` | Tracé, lissage |
| `collect_data.py` | Collecte des échantillons |
| `preprocess.py` | Traits → images 28×28 |
| `train.py` | Comparaison de modèles, validation croisée, modèle final |
| `cv_blocks.py` | Validation croisée par blocs |
| `evaluate.py` | Évaluation sur une session séparée |
| `inspect_errors.py` | Visualisation des erreurs |
| `app.py` | Application temps réel |