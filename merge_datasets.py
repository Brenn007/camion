"""Fusionne RealWaste et TrashNet en un seul dataset au format ImageFolder.

Sortie : merged/{train,validation,test}/<Classe>/<source>__<fichier>.jpg
         merged/metadata.csv (une ligne par image : split, classe, source, fichier d'origine)
         merged/report.txt (doublons retirés, comptes)

Usage : .venv/bin/python merge_datasets.py [--mode 9|organic|6]
  9       : garde les 9 classes RealWaste (par défaut)
  organic : fusionne Food Organics + Vegetation en "Organic" (8 classes)
  6       : retire Food Organics, Vegetation, Textile Trash (6 classes)
"""
import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parent
REALWASTE = ROOT / "realwaste-main" / "RealWaste"
TRASHNET = ROOT / "archive" / "Garbage classification" / "Garbage classification"
OUT = ROOT / "merged"

TRASHNET_MAP = {
    "cardboard": "Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "trash": "Miscellaneous Trash",
}
SPLITS = {"train": 0.8, "validation": 0.1, "test": 0.1}
NEAR_DUP_DIST = 4  # distance de Hamming max entre pHash pour "presque identique"
SEED = 42


def map_class(name, mode):
    if mode == "organic" and name in ("Food Organics", "Vegetation"):
        return "Organic"
    if mode == "6" and name in ("Food Organics", "Vegetation", "Textile Trash"):
        return None
    return name


def collect(mode):
    items = []
    for d in sorted(REALWASTE.iterdir()):
        if d.is_dir():
            cls = map_class(d.name, mode)
            if cls:
                items += [dict(path=p, source="realwaste", label=cls) for p in sorted(d.glob("*.jpg"))]
    for d in sorted(TRASHNET.iterdir()):
        if d.is_dir():
            cls = map_class(TRASHNET_MAP[d.name], mode)
            if cls:
                items += [dict(path=p, source="trashnet", label=cls) for p in sorted(d.glob("*.jpg"))]
    return items


def dedupe(items, log):
    # 1) doublons exacts (même fichier octet par octet)
    by_md5 = defaultdict(list)
    for it in items:
        it["md5"] = hashlib.md5(it["path"].read_bytes()).hexdigest()
        by_md5[it["md5"]].append(it)
    # 2) presque identiques (hash perceptuel)
    for it in items:
        with Image.open(it["path"]) as im:
            rgb = im.convert("RGB")
            it["phash"] = imagehash.phash(rgb)
            it["dhash"] = imagehash.dhash(rgb)

    # Regroupe les images (union-find) : même md5 ou pHash très proche
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    idx = {id(it): i for i, it in enumerate(items)}
    for group in by_md5.values():
        for it in group[1:]:
            parent[find(idx[id(it)])] = find(idx[id(group[0])])
    # Presque identiques : seulement dans la même classe, et les deux hash doivent être proches.
    # (Entre classes différentes, un petit objet sur fond uni donne des faux positifs :
    #  on ne signale un conflit d'étiquette que pour les copies exactes.)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if (a["label"] == b["label"]
                    and a["phash"] - b["phash"] <= NEAR_DUP_DIST
                    and a["dhash"] - b["dhash"] <= NEAR_DUP_DIST):
                parent[find(j)] = find(i)

    groups = defaultdict(list)
    for i, it in enumerate(items):
        groups[find(i)].append(it)

    kept = []
    for g in groups.values():
        if len(g) == 1:
            kept.append(g[0])
            continue
        labels = {it["label"] for it in g}
        names = ", ".join(f"{it['source']}/{it['path'].parent.name}/{it['path'].name}" for it in g)
        if len(labels) > 1:
            log.append(f"CONFLIT (toutes retirées) : {names}")
        else:
            kept.append(g[0])
            log.append(f"doublon (1 gardée) : {names}")
    return kept


def split(items):
    # Découpe stratifiée par (source, classe) : chaque source est présente dans chaque split
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for it in items:
        buckets[(it["source"], it["label"])].append(it)
    for key in sorted(buckets):
        b = buckets[key]
        rng.shuffle(b)
        n = len(b)
        n_test = max(1, round(n * SPLITS["test"]))
        n_val = max(1, round(n * SPLITS["validation"]))
        for k, it in enumerate(b):
            it["split"] = "test" if k < n_test else "validation" if k < n_test + n_val else "train"
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["9", "organic", "6"], default="9")
    args = ap.parse_args()

    log = []
    items = collect(args.mode)
    n0 = len(items)
    items = split(dedupe(items, log))

    if OUT.exists():
        shutil.rmtree(OUT)
    rows = []
    for it in items:
        dst = OUT / it["split"] / it["label"] / f"{it['source']}__{it['path'].name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(it["path"], dst)
        rows.append([it["split"], it["label"], it["source"], str(it["path"].relative_to(ROOT)), str(dst.relative_to(OUT))])
    with open(OUT / "metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "source", "original", "file"])
        w.writerows(rows)

    counts = Counter((it["split"], it["label"], it["source"]) for it in items)
    labels = sorted({it["label"] for it in items})
    lines = [f"mode={args.mode}  images lues={n0}  gardées={len(items)}  retirées={n0 - len(items)}", ""]
    lines.append(f"{'classe':22}" + "".join(f"{s+'/'+src[:5]:>18}" for s in SPLITS for src in ("realwaste", "trashnet")))
    for lab in labels:
        lines.append(f"{lab:22}" + "".join(f"{counts[(s, lab, src)]:>18}" for s in SPLITS for src in ("realwaste", "trashnet")))
    lines += ["", "Doublons :"] + log
    report = "\n".join(lines)
    (OUT / "report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
