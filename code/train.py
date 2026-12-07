"""
train.py — Transfer-learning trainer and evaluator for the paddy leaf disease thesis.

Two ImageNet-pretrained lightweight architectures are compared:

  * MobileNetV2      (torchvision, MobileNet_V2_Weights.IMAGENET1K_V2)
  * EfficientNet-B0  (torchvision, EfficientNet_B0_Weights.IMAGENET1K_V1)

Protocol (identical for every run, so runs are comparable):
  * Input 224x224, ImageNet mean/std normalisation.
  * Augmentation on the TRAINING split only: random horizontal/vertical flip,
    random rotation (+/-20 deg), colour jitter (brightness/contrast).
  * Class-weighted cross-entropy (weights inversely proportional to train class
    frequency) to counter class imbalance.
  * Adam optimiser. Phase 1: backbone frozen, only the new classifier head is
    trained. Phase 2: the last backbone block(s) are unfrozen and the whole
    (partial) network is fine-tuned at a lower learning rate.
  * In-dataset runs use a stratified 70/15/15 train/val/test split, seed 42.
  * Cross-dataset runs train on one source dataset and test on a DIFFERENT
    dataset, restricted to the classes the two datasets share; 15% of the
    source data is held out (stratified) as the validation set used for
    checkpoint selection. The target dataset is never seen during training.
  * The checkpoint with the best VALIDATION macro-F1 is kept and is the model
    evaluated on the test set. The test set is never used for selection.

Outputs per run (run name given with --run-name):
  * models/<run>_best.pt          best checkpoint (state_dict + metadata)
  * results/<run>_history.csv     per-epoch train loss / val macro-F1
  * results/<run>_metrics.json    accuracy, macro & weighted F1, per-class
                                  precision/recall/F1, confusion matrix,
                                  one-vs-rest ROC-AUC, parameter count, model
                                  file size, mean CPU inference time per image
  * results/<run>_predictions.csv per-image test predictions with probabilities
  * figures/<run>_training_curve.png, <run>_confusion_matrix.png,
            <run>_roc.png, <run>_per_class_f1.png

Usage:
  python train.py --arch mobilenet_v2 --mode combined
  python train.py --arch efficientnet_b0 --mode cross \
      --source RiceLeafBD --target BRRI
"""

import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEVICE = torch.device("cpu")  # this study is deliberately run CPU-only


# --------------------------------------------------------------------------- data
class LeafDataset(Dataset):
    """Image dataset built from rows of data/index.csv."""

    def __init__(self, rows, label_to_idx, transform):
        self.rows = rows
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(row["path"]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.label_to_idx[row["unified_label"]]


def load_index():
    with open(os.path.join(ROOT, "data", "index.csv"), newline="",
              encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# -------------------------------------------------------------------------- model
def build_model(arch, num_classes):
    """Pretrained backbone with a fresh linear classifier head."""
    if arch == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(arch)
    return model


def set_phase(model, arch, phase):
    """Phase 1: train head only. Phase 2: also unfreeze the last backbone blocks."""
    backbone = model.features
    for p in backbone.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if phase == 2:
        # MobileNetV2 features: 19 children; unfreeze the last 4 blocks.
        # EfficientNet-B0 features: 9 children; unfreeze the last 3 stages
        # (includes the final 1x1 conv that Grad-CAM later reads).
        n_unfreeze = 4 if arch == "mobilenet_v2" else 3
        for block in list(backbone.children())[-n_unfreeze:]:
            for p in block.parameters():
                p.requires_grad = True


# ----------------------------------------------------------------------- training
def run_epoch(model, loader, criterion, optimiser=None):
    training = optimiser is not None
    model.train() if training else model.eval()
    total_loss, all_true, all_pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if training:
                optimiser.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            if training:
                loss.backward()
                optimiser.step()
            total_loss += loss.item() * len(y)
            all_true.extend(y.tolist())
            all_pred.extend(out.argmax(1).tolist())
    return total_loss / len(loader.dataset), f1_score(
        all_true, all_pred, average="macro", zero_division=0)


@torch.no_grad()
def evaluate(model, loader, num_classes):
    """Full metric set from predicted probabilities (for ROC-AUC)."""
    model.eval()
    all_true, all_prob = [], []
    for x, y in loader:
        prob = torch.softmax(model(x.to(DEVICE)), dim=1).numpy()
        all_prob.append(prob)
        all_true.extend(y.tolist())
    probs = np.vstack(all_prob)
    preds = probs.argmax(1)
    y_true = np.array(all_true)
    report = classification_report(y_true, preds, output_dict=True, zero_division=0)
    # Macro one-vs-rest AUC as the mean of the per-class binary AUCs. (Computed
    # manually because sklearn's multi_class="ovr" path rejects the 2-class
    # case, which occurs in the RiceLeafBD<->BRRI cross-dataset runs.)
    per_class_auc = []
    for i in range(num_classes):
        y_bin = (y_true == i).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            per_class_auc.append(roc_auc_score(y_bin, probs[:, i]))
    auc = float(np.mean(per_class_auc)) if per_class_auc else None
    return {
        "accuracy": accuracy_score(y_true, preds),
        "macro_f1": f1_score(y_true, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, preds, average="weighted", zero_division=0),
        "per_class": {str(k): {"precision": v["precision"], "recall": v["recall"],
                               "f1": v["f1-score"], "support": v["support"]}
                      for k, v in report.items() if k.isdigit()},
        "confusion_matrix": confusion_matrix(y_true, preds,
                                             labels=list(range(num_classes))).tolist(),
        "roc_auc_ovr_macro": auc,
    }, y_true, probs


# ------------------------------------------------------------------------ figures
def save_run_figures(run_name, labels, history, metrics, y_true, probs):
    fig_dir = os.path.join(ROOT, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(epochs, [h["train_loss"] for h in history], "o-", label="Train loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], "s--", color="green",
             label="Val macro-F1")
    ax2.set_ylabel("Validation macro-F1")
    ax1.set_title(f"Training history — {run_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{run_name}_training_curve.png"), dpi=200)
    plt.close(fig)

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (test) — {run_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{run_name}_confusion_matrix.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, lbl in enumerate(labels):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() in (0, len(y_bin)):
            continue
        fpr, tpr, _ = roc_curve(y_bin, probs[:, i])
        ax.plot(fpr, tpr, label=f"{lbl} (AUC={roc_auc_score(y_bin, probs[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves, one-vs-rest (test) — {run_name}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{run_name}_roc.png"), dpi=200)
    plt.close(fig)

    f1s = [metrics["per_class"][str(i)]["f1"] for i in range(len(labels))]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, f1s, color="#4C72B0")
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("F1-score")
    ax.set_title(f"Per-class F1 (test) — {run_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{run_name}_per_class_f1.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True,
                    choices=["mobilenet_v2", "efficientnet_b0"])
    ap.add_argument("--mode", required=True, choices=["combined", "cross"])
    ap.add_argument("--source", default=None, help="cross mode: source dataset")
    ap.add_argument("--target", default=None, help="cross mode: target dataset")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs-phase1", type=int, default=4)
    ap.add_argument("--epochs-phase2", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-phase2", type=float, default=1e-4)
    ap.add_argument("--init-from", default=None,
                    help="resume: initialise weights (and the best-val-F1 bar) "
                         "from an existing checkpoint, e.g. after an interrupted "
                         "run; combine with --epochs-phase1 0 to run only phase 2")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rows = load_index()

    # ---- select rows and the label space for this run -------------------------
    if args.mode == "combined":
        run_rows = rows
        labels = sorted({r["unified_label"] for r in run_rows})
        run_name = args.run_name or f"combined_{args.arch}"
        train_pool, test_rows = train_test_split(
            run_rows, test_size=0.15, random_state=SEED,
            stratify=[r["unified_label"] for r in run_rows])
        train_rows, val_rows = train_test_split(
            train_pool, test_size=0.15 / 0.85, random_state=SEED,
            stratify=[r["unified_label"] for r in train_pool])
    else:
        src = [r for r in rows if r["dataset"] == args.source]
        tgt = [r for r in rows if r["dataset"] == args.target]
        shared = sorted({r["unified_label"] for r in src} &
                        {r["unified_label"] for r in tgt})
        train_pool = [r for r in src if r["unified_label"] in shared]
        test_rows = [r for r in tgt if r["unified_label"] in shared]
        labels = shared
        run_name = args.run_name or (
            f"cross_{args.source}_to_{args.target}_{args.arch}").replace(" ", "")
        train_rows, val_rows = train_test_split(
            train_pool, test_size=0.15, random_state=SEED,
            stratify=[r["unified_label"] for r in train_pool])

    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    print(f"Run {run_name}: labels={labels}")
    print(f"  train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    train_tf, eval_tf = build_transforms()
    loaders = {
        "train": DataLoader(LeafDataset(train_rows, label_to_idx, train_tf),
                            batch_size=args.batch_size, shuffle=True,
                            num_workers=2),
        "val": DataLoader(LeafDataset(val_rows, label_to_idx, eval_tf),
                          batch_size=args.batch_size, num_workers=2),
        "test": DataLoader(LeafDataset(test_rows, label_to_idx, eval_tf),
                           batch_size=args.batch_size, num_workers=2),
    }

    model = build_model(args.arch, len(labels)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())

    # class weights from the training split (inverse frequency)
    counts = np.bincount([label_to_idx[r["unified_label"]] for r in train_rows],
                         minlength=len(labels)).astype(float)
    weights = torch.tensor(counts.sum() / (len(labels) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)

    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    ckpt_path = os.path.join(ROOT, "models", f"{run_name}_best.pt")

    history, best_f1, epoch_no = [], -1.0, 0
    hist_path = os.path.join(ROOT, "results", f"{run_name}_history.csv")
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=DEVICE)
        model.load_state_dict(init_ckpt["state_dict"])
        best_f1 = float(init_ckpt.get("val_macro_f1", -1.0))
        print(f"Initialised from {args.init_from} (stored val macro-F1 {best_f1:.4f})")
        if os.path.exists(hist_path):  # continue the interrupted run's history
            with open(hist_path, newline="") as fh:
                history = [{**r, "epoch": int(r["epoch"]), "phase": int(r["phase"]),
                            "train_loss": float(r["train_loss"]),
                            "val_macro_f1": float(r["val_macro_f1"]),
                            "seconds": float(r["seconds"])}
                           for r in csv.DictReader(fh)]
            epoch_no = max(h["epoch"] for h in history)
    t_start = time.time()
    for phase, n_epochs, lr in ((1, args.epochs_phase1, args.lr),
                                (2, args.epochs_phase2, args.lr_phase2)):
        set_phase(model, args.arch, phase)
        optimiser = torch.optim.Adam(
            (p for p in model.parameters() if p.requires_grad), lr=lr)
        for _ in range(n_epochs):
            epoch_no += 1
            t0 = time.time()
            loss, _ = run_epoch(model, loaders["train"], criterion, optimiser)
            _, val_f1 = run_epoch(model, loaders["val"], criterion)
            history.append({"epoch": epoch_no, "phase": phase,
                            "train_loss": loss, "val_macro_f1": val_f1,
                            "seconds": round(time.time() - t0, 1)})
            print(f"  epoch {epoch_no} (phase {phase}) loss={loss:.4f} "
                  f"val_macro_f1={val_f1:.4f} [{history[-1]['seconds']}s]")
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save({"state_dict": model.state_dict(), "arch": args.arch,
                            "labels": labels, "val_macro_f1": val_f1},
                           ckpt_path)
            # write history incrementally so a interrupted run keeps its log
            with open(os.path.join(ROOT, "results", f"{run_name}_history.csv"),
                      "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
                w.writeheader(); w.writerows(history)
    train_seconds = time.time() - t_start

    # ---- evaluate the BEST checkpoint on the untouched test split -------------
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    metrics, y_true, probs = evaluate(model, loaders["test"], len(labels))
    metrics.update({
        "run_name": run_name, "arch": args.arch, "mode": args.mode,
        "source": args.source, "target": args.target, "labels": labels,
        "n_train": len(train_rows), "n_val": len(val_rows),
        "n_test": len(test_rows), "best_val_macro_f1": best_f1,
        "parameters": n_params, "training_seconds": round(train_seconds, 1),
        "model_file_mb": round(os.path.getsize(ckpt_path) / 1e6, 2),
    })

    # mean CPU inference time per image (batch size 1, first 50 test images)
    sample_rows = test_rows[:50]
    single = LeafDataset(sample_rows, label_to_idx, eval_tf)
    times = []
    with torch.no_grad():
        for i in range(len(single)):
            x, _ = single[i]
            t0 = time.perf_counter()
            model(x.unsqueeze(0))
            times.append(time.perf_counter() - t0)
    metrics["cpu_inference_ms_per_image"] = round(float(np.mean(times)) * 1000, 1)

    with open(os.path.join(ROOT, "results", f"{run_name}_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(ROOT, "results", f"{run_name}_history.csv"), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)
    with open(os.path.join(ROOT, "results", f"{run_name}_predictions.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "dataset", "true_label", "predicted_label"] +
                   [f"prob_{lbl}" for lbl in labels])
        preds = probs.argmax(1)
        for row, yt, pr, prob in zip(test_rows, y_true, preds, probs):
            w.writerow([row["path"], row["dataset"], labels[yt], labels[pr]] +
                       [f"{p:.4f}" for p in prob])

    save_run_figures(run_name, labels, history, metrics, y_true, probs)
    print(json.dumps({k: metrics[k] for k in
                      ("accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr_macro",
                       "parameters", "model_file_mb",
                       "cpu_inference_ms_per_image")}, indent=2))
    print(f"Finished {run_name} in {train_seconds/60:.1f} min (training)")


if __name__ == "__main__":
    main()
