# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers>=5", "datasets", "accelerate", "evaluate", "scikit-learn", "pillow"]
# ///
"""Fine-tune google/vit-base-patch16-224-in21k sur le dataset fusionné (merged/).

Test rapide en local (CPU/Mac, quelques images, 1 époque) :
    .venv/bin/python train.py --smoke-test

Entraînement complet (GPU) :
    python train.py --data merged --epochs 10
    python train.py --data <compte>/<dataset-prive> --epochs 10   # dataset sur le Hub

Rien n'est publié sur le Hub sauf si on passe --push-to-hub <compte>/<nom>.
"""
import argparse
import json
import time

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import transforms as T
from transformers import (AutoImageProcessor, Trainer, TrainingArguments,
                          ViTForImageClassification)

MODEL = "google/vit-base-patch16-224-in21k"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="merged", help="dossier ImageFolder local ou id d'un dataset du Hub")
    ap.add_argument("--out", default="vit-waste")
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-train", type=int, default=None, help="limite d'images (debug)")
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--smoke-test", action="store_true", help="64 images, 1 époque, pour vérifier que tout tourne")
    ap.add_argument("--push-to-hub", default=None, help="id du repo modèle (seulement si on veut publier)")
    a = ap.parse_args()
    if a.smoke_test:
        a.max_train, a.max_eval, a.epochs, a.batch_size = 64, 32, 1, 8
    return a


def load(data):
    if "/" in data and not data.startswith((".", "/")) and not __import__("os").path.isdir(data):
        return load_dataset(data)
    files = {s: f"{data}/{s}/**" for s in ("train", "validation", "test")}
    return load_dataset("imagefolder", data_files=files)


def main():
    a = parse()
    ds = load(a.data)
    labels = ds["train"].features["label"].names
    id2label = dict(enumerate(labels))
    label2id = {v: k for k, v in id2label.items()}
    print("classes :", labels, {s: len(ds[s]) for s in ds})

    rng = 42
    if a.max_train:
        ds["train"] = ds["train"].shuffle(seed=rng).select(range(min(a.max_train, len(ds["train"]))))
    if a.max_eval:
        for s in ("validation", "test"):
            ds[s] = ds[s].shuffle(seed=rng).select(range(min(a.max_eval, len(ds[s]))))

    proc = AutoImageProcessor.from_pretrained(MODEL)
    size = proc.size["height"]
    norm = T.Normalize(mean=proc.image_mean, std=proc.image_std)
    train_tf = T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                          T.RandomRotation(15), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), norm])

    def make(tf):
        def f(batch):
            batch["pixel_values"] = [tf(im.convert("RGB")) for im in batch["image"]]
            return batch
        return f

    ds["train"].set_transform(make(train_tf))
    for s in ("validation", "test"):
        ds[s].set_transform(make(eval_tf))

    def collate(ex):
        return {"pixel_values": torch.stack([e["pixel_values"] for e in ex]),
                "labels": torch.tensor([e["label"] for e in ex])}

    def metrics(p):
        pred = p.predictions.argmax(-1)
        return {"accuracy": float((pred == p.label_ids).mean())}

    model = ViTForImageClassification.from_pretrained(MODEL, num_labels=len(labels),
                                                      id2label=id2label, label2id=label2id)
    cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        learning_rate=a.lr,
        weight_decay=0.05,
        warmup_steps=0.1,  # < 1 = proportion des pas (transformers 5)
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        # Pas de load_best_model_at_end : avec transformers 5 le rechargement interne
        # ne convertit pas les noms des poids. On recharge le meilleur checkpoint nous-mêmes.
        metric_for_best_model="accuracy",
        bf16=cuda,
        dataloader_num_workers=8 if cuda else 0,
        remove_unused_columns=False,
        logging_steps=10,
        report_to="none",
        push_to_hub=bool(a.push_to_hub),
        hub_model_id=a.push_to_hub,
        hub_private_repo=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["validation"],
                      data_collator=collate, compute_metrics=metrics)
    t0 = time.time()
    trainer.train()
    print(f"durée entraînement : {time.time() - t0:.0f} s")
    best = trainer.state.best_model_checkpoint
    if best:
        print("meilleur checkpoint :", best, "accuracy val =", trainer.state.best_metric)
        trainer.model = ViTForImageClassification.from_pretrained(best).to(trainer.args.device)
        trainer.model_wrapped = trainer.model

    # Évaluation finale sur le test, globale et par source
    out = trainer.predict(ds["test"])
    pred, y = out.predictions.argmax(-1), out.label_ids
    present = sorted(set(y) | set(pred))
    report = classification_report(y, pred, labels=present, target_names=[labels[i] for i in present],
                                   zero_division=0, output_dict=True)
    print(classification_report(y, pred, labels=present, target_names=[labels[i] for i in present], zero_division=0))
    if "image" in ds["test"].column_names:
        ds["test"].reset_format()
        src = ["trashnet" if "trashnet__" in (im.filename or "") else "realwaste" for im in ds["test"]["image"]]
        for s in ("realwaste", "trashnet"):
            m = np.array([x == s for x in src])
            if m.any():
                acc = float((pred[m] == y[m]).mean())
                report[f"accuracy_{s}"] = acc
                print(f"précision test {s} : {acc:.3f} ({m.sum()} images)")
    report["confusion_matrix"] = confusion_matrix(y, pred).tolist()
    with open(f"{a.out}/test_report.json", "w") as f:
        json.dump(report, f, indent=2)

    trainer.save_model(a.out)
    proc.save_pretrained(a.out)
    if a.push_to_hub:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
