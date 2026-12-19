import csv
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_f1_score,
    binary_precision,
    binary_recall,
)

from autoencoder import train_autoencoder
from cutmix import guided_cutmix
from data import DATA, EPOCHS, PATIENCE, SEED, Pipes, split_data, splits
from models import EfficientLocal, FineTuneClassifier, LocalClassifier, ResNet34Local


@torch.no_grad()
def extract(model, samples):
    model.eval()
    loader = DataLoader(Pipes(samples), 16)
    views = None
    count = 4
    for view in range(count):
        dims = [[], [3], [2], [2, 3]][view]
        offset = 0
        for x, _ in loader:
            batch = model.features(x.flip(dims).contiguous(memory_format=torch.channels_last))
            if views is None:
                views = batch.new_empty((count, len(samples), *batch.shape[1:]))
            views[view, offset : offset + len(x)] = batch
            offset += len(x)
    return views


def fit(
    model, features, labels, n, out, pos_weight=15, backbone_lr=0.0001, order=None, augmented=None
):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model.head = LocalClassifier().head if model.channels == 256 else model.make_head()
    ids = torch.arange(len(labels)) if order is None else torch.as_tensor(order)
    val = features[:4, ids[n:]].flatten(0, 1).contiguous(memory_format=torch.channels_last)
    target = labels[n:].long()
    weight = labels.new_tensor(pos_weight)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    model.net.eval()
    groups = [{"params": model.head.parameters(), "lr": 0.003}]
    backbone = [p for p in model.net.parameters() if p.requires_grad]
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr})
    optimizer = torch.optim.AdamW(groups)
    best = -1
    out.mkdir(parents=True, exist_ok=True)
    with (out / "history.csv").open("w", newline="") as file:
        for epoch in range(1, EPOCHS + 1):
            model.head.train()
            total = 0
            train_pred = torch.empty(n, dtype=torch.long)
            for idx in torch.randperm(n).split(32):
                images = features[torch.randint(len(features), idx.shape), ids[idx]]
                targets = labels[idx]
                if augmented is not None:
                    extra, soft_labels, rng = augmented
                    use = torch.rand(len(idx), generator=rng) < 0.25
                    images[use] = extra[idx[use]]
                    targets[use] = soft_labels[idx[use]]
                logits = model.classify(images.contiguous(memory_format=torch.channels_last))
                loss = loss_fn(logits, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
                train_pred[idx] = (logits.detach() > 0).long()
            model.eval()
            with torch.no_grad():
                scores = model.classify(val).reshape(4, -1)
                logits = scores.mean(0)
                pred = (logits > 0).long()
                row = {
                    "epoch": epoch,
                    "train_loss": total / n,
                    "train_f1": binary_f1_score(train_pred, labels[:n].long()).item()
                    if augmented is None
                    else None,
                    "loss": loss_fn(logits, labels[n:]).item(),
                    "accuracy": binary_accuracy(pred, target).item(),
                    "precision": binary_precision(pred, target).item(),
                    "recall": binary_recall(pred, target).item(),
                    "f1": binary_f1_score(pred, target).item(),
                    "missed": int(((pred == 0) & (target == 1)).sum()),
                    "f1_original": binary_f1_score((scores[0] > 0).long(), target).item(),
                }
            if epoch == 1:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(f"Epoch {epoch}, F1 = {row['f1']:.4f}")
            if row["f1"] > best:
                best, best_epoch = (row["f1"], epoch)
                torch.save(model.state_dict(), out / "best.pt")
            elif epoch - best_epoch >= PATIENCE:
                break
    print(f"Best epoch {best_epoch}, F1 = {best:.4f}")
    return best_epoch


def metrics(labels, scores):
    y = labels.long()
    p = (scores > 0).long()
    return {
        "f1": binary_f1_score(p, y).item(),
        "precision": binary_precision(p, y).item(),
        "recall": binary_recall(p, y).item(),
        "accuracy": binary_accuracy(p, y).item(),
        "tp": int((p * y).sum()),
        "fp": int((p > y).sum()),
        "fn": int((p < y).sum()),
        "tn": int((p + y == 0).sum()),
    }


def evaluate(
    samples, features, model_cls, out, pos_weight=15, backbone_lr=0.0001, augmentation=None
):
    y = torch.tensor([label for _, label in samples], dtype=torch.float32)
    scores = torch.full_like(y, torch.nan)
    fold_ids = torch.zeros_like(y, dtype=torch.long)
    rows = []
    for fold, train, val, test in splits(samples, y):
        order = train.tolist() + val.tolist()
        assert set(order).isdisjoint(test) and (not fold_ids[test].any())
        folder = out / f"fold_{fold}"
        model = model_cls(pretrained=True).eval()
        extra = augmentation(model, train, fold) if augmentation else None
        epoch = fit(
            model,
            features,
            y[order],
            len(train),
            folder,
            pos_weight,
            backbone_lr=backbone_lr,
            order=order,
            augmented=extra,
        )
        del extra
        model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
        model.eval()
        with torch.no_grad():
            x = features[:4, test].flatten(0, 1).contiguous(memory_format=torch.channels_last)
            scores[test] = model.classify(x).reshape(4, -1).mean(0)
        fold_ids[test] = fold
        rows.append(dict(fold=fold, epoch=epoch, **metrics(y[test], scores[test])))
        print(rows[-1], flush=True)
    assert torch.isfinite(scores).all() and (fold_ids > 0).all()
    with (out / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "fold", "label", "probability", "prediction"])
        for (path, label), fold, score in zip(samples, fold_ids, scores):
            writer.writerow([path.name, int(fold), label, score.sigmoid().item(), int(score > 0)])
    values = [row["f1"] for row in rows]
    print(f"Mean F1 {mean(values):.4f}, standard deviation {stdev(values):.4f}")
    rows.append(dict(fold="OOF", epoch="", **metrics(y, scores)))
    print(rows[-1])
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def train_network(samples, cls, name, augmentation=None):
    torch.set_num_threads(5 if augmentation else 6)
    features = extract(cls(pretrained=True), samples)
    evaluate(samples, features, cls, Path("results") / name, augmentation=augmentation)


if __name__ == "__main__":
    train, val = split_data(DATA)
    samples = train + val
    train_network(samples, FineTuneClassifier, "cv_weight15")
    train_network(samples, ResNet34Local, "cv_resnet34")
    train_network(samples, EfficientLocal, "cv_efficient")
    train_autoencoder()
    train_network(samples, FineTuneClassifier, "cv_cutmix_guided", guided_cutmix(samples))
