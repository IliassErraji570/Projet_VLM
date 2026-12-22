"""Téléchargements avec registre : le projet entier doit rester sous 5 Go de réseau."""
import io
import json
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data" / "network_ledger.json"
BUDGET_BYTES = 5_000_000_000
_lock = threading.Lock()


def _entries():
    return json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else []


def total_used():
    return sum(e["bytes"] for e in _entries())


def check_budget(planned):
    """Lève une erreur AVANT le téléchargement si le plafond serait dépassé."""
    used = total_used()
    if used + planned > BUDGET_BYTES:
        raise RuntimeError(
            f"Budget réseau dépassé : {used / 1e9:.2f} Go utilisés + {planned / 1e9:.2f} Go prévus > 5 Go"
        )


def record(what, n_bytes):
    with _lock:
        entries = _entries()
        entries.append({"what": what, "bytes": int(n_bytes), "date": time.strftime("%Y-%m-%d %H:%M:%S")})
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        LEDGER.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


def get(url, headers=None, timeout=30, retries=3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as r:
                return r.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(1 + attempt)


class RemoteFile(io.RawIOBase):
    """Fichier distant lu par plages HTTP : permet d'ouvrir un zip sans le télécharger en entier."""

    def __init__(self, url):
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0
        self.downloaded = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def fetch(self, start, end):
        data = get(self.url, {"Range": f"bytes={start}-{end}"})
        with _lock:
            self.downloaded += len(data)
        return data

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        data = self.fetch(self.pos, min(self.pos + len(buffer), self.size) - 1)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)
