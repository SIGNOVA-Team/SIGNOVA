from pathlib import Path
from urllib.request import urlretrieve
import json

ROOT = Path(__file__).resolve().parent

BASE_URL = (
    "https://huggingface.co/DF-Team/sli-sentences/resolve/d4dab591cc04b109ca91e8cf23a451477fdce903/"
)

FILES = [
    "sli-sentences-phone-v1.onnx",
    "vocab.json",
    "face_idx.json",
    "conventions.json",
]

for name in FILES:
    destination = ROOT / name

    if not destination.exists():
        print("Downloading:", name)
        temp = destination.with_suffix(".tmp")
        urlretrieve(BASE_URL + name, temp)
        temp.replace(destination)

    print("Ready:", name)

p = ROOT / "vocab.json"
vocab = json.loads(p.read_text(encoding="utf-8-sig"))

vocab.pop("lookup", None)

p.write_text(
    json.dumps(vocab, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("ALL MODEL ASSETS READY")

