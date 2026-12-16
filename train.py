# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "scikit-learn", "pillow", "numpy"]
# ///
"""Entraîne un classifieur d'images de déchets sur le dossier merged/ (9 classes).

Le modèle pré-entraîné est téléchargé automatiquement depuis le Hugging Face Hub
(par défaut google/vit-base-patch16-224-in21k), puis fine-tuné avec une boucle
PyTorch simple. Le dataset est lu directement au format ImageFolder.

Lancer (uv installe les dépendances tout seul) :
    uv run train.py --smoke-test          # essai rapide : quelques images, 1 époque
    uv run train.py                       # entraînement complet (10 époques)
    uv run train.py --model google/vit-base-patch16-224 --epochs 5 --batch-size 16

Sortie (dossier --out, par défaut runs/vit-waste) :
    best/              meilleur modèle (sur la validation) + son processeur d'images
    history.json       pertes et précisions par époque
    test_report.json   rapport final sur le test (par classe, par source, matrice de confusion)
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T
from transformers import (AutoImageProcessor, AutoModelForImageClassification,
                          get_cosine_schedule_with_warmup)

SPLITS = ("train", "validation", "test")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="merged", help="dossier avec train/ validation/ test/")
    ap.add_argument("--model", default="google/vit-base-patch16-224-in21k", help="modèle du Hub à fine-tuner")
    ap.add_argument("--out", default="runs/vit-waste")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.1, help="part des pas en montée du learning rate")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=None, help="processus de chargement (défaut : auto)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=None, help="limite d'images d'entraînement (debug)")
    ap.add_argument("--max-eval", type=int, default=None, help="limite d'images validation/test (debug)")
    ap.add_argument("--smoke-test", action="store_true", help="64 images, 1 époque : vérifie que tout tourne")
    a = ap.parse_args()
    if a.smoke_test:
        a.max_train, a.max_eval, a.epochs, a.batch_size = 64, 32, 1, 8
    return a


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(processor):
    size = processor.size.get("height") or processor.size.get("shortest_edge") or 224
    norm = T.Normalize(mean=processor.image_mean, std=processor.image_std)
    train_tf = T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        norm,
    ])
    eval_tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), norm])
    return train_tf, eval_tf


def load_splits(root, train_tf, eval_tf, a):
    root = Path(root)
    missing = [s for s in SPLITS if not (root / s).is_dir()]
    if missing:
        raise SystemExit(f"Dossiers manquants dans {root} : {missing} (lancer merge_datasets.py d'abord)")
    ds = {s: datasets.ImageFolder(root / s, transform=train_tf if s == "train" else eval_tf) for s in SPLITS}
    classes = ds["train"].classes
    for s in SPLITS[1:]:
        if ds[s].classes != classes:
            raise SystemExit(f"Les classes de {s} ne correspondent pas à celles de train")

    gen = torch.Generator().manual_seed(a.seed)
    limits = {"train": a.max_train, "validation": a.max_eval, "test": a.max_eval}
    for s, n in limits.items():
        if n and n < len(ds[s]):
            ds[s] = Subset(ds[s], torch.randperm(len(ds[s]), generator=gen)[:n].tolist())
    return ds, classes


def image_paths(ds):
    """Chemins des images d'un ImageFolder (ou d'un Subset), dans l'ordre du dataset."""
    if isinstance(ds, Subset):
        return [ds.dataset.samples[i][0] for i in ds.indices]
    return [p for p, _ in ds.samples]


def run_epoch(model, loader, device, criterion, amp_dtype, optimizer=None, scheduler=None, log_every=20):
    """Une passe sur le loader. Entraîne si un optimizer est donné, sinon évalue.
    Renvoie (perte moyenne, précision, prédictions, vraies étiquettes)."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets = 0.0, [], []
    t0 = time.time()
    for step, (x, y) in enumerate(loader, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), \
                torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(pixel_values=x).logits
            loss = criterion(logits.float(), y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step % log_every == 0 or step == len(loader):
                print(f"  pas {step}/{len(loader)}  perte {loss.item():.4f}  "
                      f"lr {scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
        total_loss += loss.item() * y.size(0)
        preds.append(logits.argmax(-1).cpu())
        targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return total_loss / len(targets), float((preds == targets).mean()), preds, targets


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # accents lisibles dans la console Windows
    a = parse_args()
    seed_everything(a.seed)
    device = pick_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # Le processeur et le modèle sont téléchargés depuis le Hub (mis en cache ensuite)
    print(f"Téléchargement / chargement de {a.model} ...")
    processor = AutoImageProcessor.from_pretrained(a.model)
    train_tf, eval_tf = build_transforms(processor)
    ds, classes = load_splits(a.data, train_tf, eval_tf, a)
    print("classes :", classes)
    print("images :", {s: len(ds[s]) for s in SPLITS}, "| appareil :", device)

    id2label = dict(enumerate(classes))
    model = AutoModelForImageClassification.from_pretrained(
        a.model,
        num_labels=len(classes),
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
        ignore_mismatched_sizes=True,  # remplace la tête de classification d'origine
    ).to(device)

    workers = a.workers if a.workers is not None else (4 if device.type == "cuda" else 0)
    pin = device.type == "cuda"
    loaders = {
        s: DataLoader(ds[s], batch_size=a.batch_size, shuffle=(s == "train"), num_workers=workers,
                      pin_memory=pin, persistent_workers=workers > 0)
        for s in SPLITS
    }

    # Précision mixte bf16 sur les GPU récents (pas de GradScaler nécessaire), sinon float32
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else None

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    eval_criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total_steps = a.epochs * len(loaders["train"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(a.warmup * total_steps), total_steps)

    best_dir = out / "best"
    best_acc, history = -1.0, []
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        print(f"\nÉpoque {epoch}/{a.epochs}")
        tr_loss, tr_acc, _, _ = run_epoch(model, loaders["train"], device, criterion, amp_dtype,
                                          optimizer, scheduler)
        va_loss, va_acc, _, _ = run_epoch(model, loaders["validation"], device, eval_criterion, amp_dtype)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"  train : perte {tr_loss:.4f} précision {tr_acc:.3f} | "
              f"validation : perte {va_loss:.4f} précision {va_acc:.3f}")
        if va_acc > best_acc:
            best_acc = va_acc
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            print(f"  nouveau meilleur modèle -> {best_dir}")
        (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"\nDurée d'entraînement : {time.time() - t_start:.0f} s, meilleure validation : {best_acc:.3f}")

    # Évaluation finale du meilleur modèle sur le test
    model = AutoModelForImageClassification.from_pretrained(best_dir).to(device)
    _, test_acc, pred, y = run_epoch(model, loaders["test"], device, eval_criterion, amp_dtype)
    present = sorted(set(y) | set(pred))
    names = [classes[i] for i in present]
    print(f"\nPrécision test : {test_acc:.3f}")
    print(classification_report(y, pred, labels=present, target_names=names, zero_division=0))
    report = classification_report(y, pred, labels=present, target_names=names,
                                   zero_division=0, output_dict=True)

    # Précision par source (le nom de fichier commence par realwaste__ ou trashnet__)
    sources = np.array([Path(p).name.split("__")[0] for p in image_paths(ds["test"])])
    for src in sorted(set(sources)):
        m = sources == src
        acc = float((pred[m] == y[m]).mean())
        report[f"accuracy_{src}"] = acc
        print(f"précision test {src} : {acc:.3f} ({m.sum()} images)")

    report["confusion_matrix"] = confusion_matrix(y, pred, labels=list(range(len(classes)))).tolist()
    report["classes"] = classes
    report["best_val_accuracy"] = best_acc
    (out / "test_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nRapport : {out / 'test_report.json'} | modèle : {best_dir}")


if __name__ == "__main__":
    main()
