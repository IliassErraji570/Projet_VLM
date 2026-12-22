"""Télécharge les deux VLMs dans models/ (reprise possible, révision figée, budget vérifié).

N'utilise que la bibliothèque standard.  Lancer :  python src/download_models.py [clé ...]
"""
import hashlib
import json
import sys
import urllib.request

from net import ROOT, check_budget, get, record

MODELS = {
    "qwen": "Qwen/Qwen3.5-0.8B",
    "smolvlm": "HuggingFaceTB/SmolVLM-256M-Instruct",
}
LOCK = ROOT / "configs" / "model_revisions.json"
KEEP = (".json", ".safetensors", ".jinja", ".txt", "README.md", "LICENSE")


def download(key):
    repo = MODELS[key]
    target = ROOT / "models" / key
    target.mkdir(parents=True, exist_ok=True)
    revisions = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    revision = revisions.get(key, {}).get("revision", "main")
    info = json.loads(get(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"))
    files = [s for s in info["siblings"] if "/" not in s["rfilename"] and s["rfilename"].endswith(KEEP)]

    def remaining(s):
        path = target / s["rfilename"]
        return s["size"] - (path.stat().st_size if path.exists() else 0)

    check_budget(sum(max(0, remaining(s)) for s in files))
    received = 0
    try:
        for s in files:
            path, left = target / s["rfilename"], remaining(s)
            if left > 0:
                url = f"https://huggingface.co/{repo}/resolve/{info['sha']}/{s['rfilename']}"
                offset = s["size"] - left
                req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
                with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab" if offset else "wb") as f:
                    if offset and r.status != 206:
                        raise OSError("Le serveur ne permet pas la reprise")
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        received += len(chunk)
            expected = (s.get("lfs") or {}).get("sha256")
            if expected:
                with open(path, "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise OSError(f"SHA-256 incorrect : {path}")
    finally:
        if received:
            record(f"Modèle {repo}", received)
    return key, {"repo": repo, "revision": info["sha"]}


if __name__ == "__main__":
    for k in sys.argv[1:] or MODELS:
        key, meta = download(k)
        revisions = json.loads(LOCK.read_text()) if LOCK.exists() else {}
        revisions[key] = meta
        LOCK.parent.mkdir(exist_ok=True)
        LOCK.write_text(json.dumps(revisions, indent=2))
        print("OK", key, meta, flush=True)
