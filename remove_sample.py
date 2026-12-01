import argparse
import json
from pathlib import Path

FILE = Path("data/raw/samples.jsonl")

parser = argparse.ArgumentParser()
parser.add_argument("label")
parser.add_argument("position", type=int, help="position (à partir de 0) parmi les échantillons de cette lettre")
args = parser.parse_args()

kept, seen, removed = [], -1, False
for line in FILE.read_text(encoding="utf-8").splitlines():
    if json.loads(line)["label"] == args.label.upper():
        seen += 1
        if seen == args.position:
            removed = True
            continue
    kept.append(line)

if removed:
    FILE.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"Échantillon {args.label.upper()} n°{args.position} supprimé.")
else:
    print("Rien trouvé à cette position.")