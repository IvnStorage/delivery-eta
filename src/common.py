import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
HOUR = 3600


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_version():
    files = [ROOT / "config.json", ROOT / "requirements.txt"]
    for folder in ("src", "data", "tests"):
        files.extend((ROOT / folder).glob("*.py"))
    manifest = "\n".join(f"{p.relative_to(ROOT).as_posix()} {digest(p)}" for p in sorted(files))
    return hashlib.sha256(manifest.encode()).hexdigest()
