"""Téléchargement et préparation des deux jeux de données notés par des humains.

- Flickr8k-Expert : couples (image, légende) notés de 1 à 4 par trois experts.
- AGIQA-3K : images générées par IA, avec note humaine moyenne d'alignement au prompt (MOS).

Lancer :  python src/data.py
"""
import csv
import io
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from net import ROOT, RemoteFile, check_budget, get, record

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FLICKR = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
AGIQA = "https://huggingface.co/datasets/strawhat/agiqa-3k/resolve/main/"
N_FLICKR_IMAGES = 500
N_AGIQA_IMAGES = 1000
SEED = 42


def _extract_remote(remote, info):
    """Télécharge un seul membre du zip distant et vérifie son CRC."""
    # En-tête local : 30 octets + nom + champ « extra » (longueur connue seulement après lecture).
    margin = 30 + len(info.filename.encode()) + 256
    end = min(info.header_offset + margin + info.compress_size, remote.size) - 1
    blob = remote.fetch(info.header_offset, end)
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    start = 30 + name_len + extra_len
    payload = blob[start : start + info.compress_size]
    data = zlib.decompress(payload, -15) if info.compress_type == zipfile.ZIP_DEFLATED else payload
    if zlib.crc32(data) != info.CRC:
        raise OSError(f"CRC incorrect : {info.filename}")
    return data


def prepare_flickr():
    text_dir = RAW / "flickr8k_text"
    images_dir = RAW / "flickr8k_images"
    text_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    names = ["ExpertAnnotations.txt", "Flickr8k.token.txt"]
    if not all((text_dir / n).exists() for n in names):
        check_budget(3_000_000)
        blob = get(FLICKR + "Flickr8k_text.zip")
        record("Flickr8k textes et notes expertes", len(blob))
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for n in names:
                (text_dir / n).write_bytes(z.read(n))

    captions = {}
    for line in (text_dir / "Flickr8k.token.txt").read_text(encoding="utf-8").splitlines():
        key, caption = line.split("\t", 1)
        captions[key] = caption.strip()

    rows = []
    for line in (text_dir / "ExpertAnnotations.txt").read_text(encoding="utf-8").splitlines():
        image, caption_id, *scores = line.split("\t")
        # Les couples (image, sa propre légende) sont exclus, comme dans la littérature.
        if caption_id.split("#")[0] == image or caption_id not in captions:
            continue
        s = [int(x) for x in scores]
        rows.append([image, caption_id, captions[caption_id], *s, float(np.mean(s))])
    df = pd.DataFrame(rows, columns=["image", "caption_id", "text", "h1", "h2", "h3", "human"])

    images = np.array(sorted(df.image.unique()))
    keep = np.random.default_rng(SEED).choice(images, min(N_FLICKR_IMAGES, len(images)), replace=False)
    df = df[df.image.isin(set(keep))]

    missing = [n for n in keep if not (images_dir / n).exists()]
    if missing:
        remote = RemoteFile(FLICKR + "Flickr8k_Dataset.zip")
        with zipfile.ZipFile(io.BufferedReader(remote, 1 << 18)) as z:
            infos = {i.filename.split("/")[-1]: i for i in z.infolist() if "__MACOSX" not in i.filename}
        todo = [infos[n] for n in missing if n in infos]
        check_budget(sum(i.compress_size for i in todo))

        def fetch(info):
            (images_dir / info.filename.split("/")[-1]).write_bytes(_extract_remote(remote, info))

        try:
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(fetch, todo))
        finally:
            record(f"Flickr8k images ({len(todo)})", remote.downloaded)

    df = df[df.image.map(lambda n: (images_dir / n).exists())].copy()
    df["path"] = "data/raw/flickr8k_images/" + df.image
    df.insert(0, "id", [f"flickr_{i:05d}" for i in range(len(df))])
    df.to_csv(PROCESSED / "flickr8k_expert.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    return df


def prepare_agiqa():
    images_dir = RAW / "agiqa_images"
    images_dir.mkdir(parents=True, exist_ok=True)
    table = RAW / "agiqa.csv"
    if not table.exists():
        blob = get(AGIQA + "data.csv")
        record("AGIQA-3K notes humaines", len(blob))
        table.write_bytes(blob)
    df = pd.read_csv(table).dropna(subset=["prompt", "mos_align"])
    df["generator"] = df.name.str.split("_").str[0]
    df = df.sample(min(N_AGIQA_IMAGES, len(df)), random_state=SEED).sort_values("name")

    missing = [n for n in df.name if not (images_dir / n).exists()]
    if missing:
        check_budget(len(missing) * 60_000)

        def fetch(name):
            blob = get(AGIQA + "images/" + name)
            (images_dir / name).write_bytes(blob)
            return len(blob)

        with ThreadPoolExecutor(8) as pool:
            record(f"AGIQA-3K images ({len(missing)})", sum(pool.map(fetch, missing)))

    out = pd.DataFrame({
        "id": [f"agiqa_{i:05d}" for i in range(len(df))],
        "image": df.name.values,
        "text": df.prompt.values,
        "human": df.mos_align.values,
        "human_std": df.std_align.values,
        "human_quality": df.mos_quality.values,
        "generator": df.generator.values,
        "path": ("data/raw/agiqa_images/" + df.name).values,
    })
    out.to_csv(PROCESSED / "agiqa.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    return out


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, fn in [("Flickr8k-Expert", prepare_flickr), ("AGIQA-3K", prepare_agiqa)]:
        d = fn()
        print(f"{name} : {len(d)} couples, {d.image.nunique()} images, note humaine moyenne {d.human.mean():.2f}")
