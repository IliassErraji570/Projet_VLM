"""Crée projet_vlm.zip, à envoyer pour la présentation (modèles inclus, sans photos Flickr8k ni .venv)."""
import zipfile

from net import ROOT

OUT = ROOT / "projet_vlm.zip"
SKIP_DIRS = {".venv", ".git", "__pycache__", ".ipynb_checkpoints", "data/raw", "data/processed", "results/smoke"}
SKIP_FILES = {"data/network_ledger.json", "projet_vlm.zip", "projet_vlm.zip.tmp", "results/figures/gallery_flickr8k_expert.png"}


def files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        parents = {rel, *("/".join(rel.split("/")[:i]) for i in range(1, rel.count("/") + 1))}
        if p.is_file() and rel not in SKIP_FILES and not parents & SKIP_DIRS and "__pycache__" not in rel:
            yield p, rel


def main():
    tmp = OUT.with_name(OUT.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p, rel in files():
            method = zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
            z.write(p, "projet_vlm/" + rel, compress_type=method)
    tmp.replace(OUT)
    print(f"OK {OUT.name} : {OUT.stat().st_size / 1e9:.2f} Go")


if __name__ == "__main__":
    main()
