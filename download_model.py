import urllib.request
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")
DEST = Path("models/hand_landmarker.task")

DEST.parent.mkdir(exist_ok=True)
if DEST.exists():
    print(f"Déjà présent : {DEST}")
else:
    print("Téléchargement du modèle de suivi de main...")
    urllib.request.urlretrieve(URL, DEST)
    print(f"OK : {DEST}")