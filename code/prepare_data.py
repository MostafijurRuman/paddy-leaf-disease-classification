"""
prepare_data.py — Build the unified dataset index for the paddy leaf disease thesis.

The study combines three public Bangladeshi rice-leaf image datasets:

  1. RiceLeafBD      (Mendeley, DOI 10.17632/kx9rx8p2mz.1) — images in class folders
  2. Dhan-Shomadhan  (Mendeley, DOI 10.17632/znsxdctwtt.1) — flat folder; the label of
                     every image is taken from the dataset's own bundled metadata file
                     ``Dhan-Shomadhan_picture_Information.csv`` (not guessed from the
                     filename, although the filename prefixes agree with the CSV)
  3. BRRI Rice Leaf Disease and Pest, Original Dataset only
                     (Mendeley, DOI 10.17632/vwv3nry3wr.1) — images in class folders.
                     The BRRI *Augmented* images are NOT used: training on augmented
                     copies of test images would leak information between splits.

All images are mapped onto ONE unified label space so that the three datasets can be
merged and, more importantly, so that a model trained on one dataset can be tested on
another (cross-dataset evaluation) using exactly the same class definitions:

    Unified label space = {Healthy, Rice Blast, Brown Spot, Tungro, Leaf Scald,
                           Sheath Blight}

Dataset coverage of the unified space (gaps are a finding of the study, not an error):
  * RiceLeafBD     has Healthy, Brown Spot, Tungro
                   (no Rice Blast, Leaf Scald or Sheath Blight)
  * Dhan-Shomadhan has Rice Blast, Brown Spot, Tungro, Leaf Scald, Sheath Blight
                   (no Healthy class at all)
  * BRRI           has Healthy, Rice Blast, Tungro, Leaf Scald
                   (no Brown Spot, no Sheath Blight)

EXCLUSIONS (deliberate, documented here so the methodology chapter can cite them):
  * BRRI folder "Rice" (16 images) is EXCLUDED. Unlike every other BRRI folder it is
    not a disease or health label — it appears to be a generic/unlabelled leftover
    class in the source data, so no trustworthy ground-truth label exists for it.
  * BRRI folders "Insect", "Rice Leaffolder" and "Rice Stripes" are excluded because
    they are pest-damage / other-condition categories outside the unified leaf-disease
    label space defined above.
  * RiceLeafBD folder "Bacterial Leaf Blight" (422 images) is excluded from the
    unified experiments because the unified label space of this study is restricted
    to the six classes listed above; BLB occurs in only one of the three source
    datasets and has no counterpart for cross-dataset comparison. The exclusion is
    reported openly in the results so the combined-dataset totals can be audited.

Output: data/index.csv with columns  path,dataset,original_label,unified_label
Also writes two dataset figures: figures/class_distribution.png and
figures/sample_images.png (a grid of real sample images, one per dataset x class).
"""

import csv
import os
import random
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIGURES = os.path.join(ROOT, "figures")

UNIFIED_LABELS = ["Healthy", "Rice Blast", "Brown Spot", "Tungro",
                  "Leaf Scald", "Sheath Blight"]

# ---------------------------------------------------------------- RiceLeafBD ----
RICELEAFBD_MAP = {
    "Healthy Leaf": "Healthy",
    "Brown Spot": "Brown Spot",
    "Tungro Virus": "Tungro",
    # "Bacterial Leaf Blight" intentionally absent -> excluded (see docstring).
}

# ----------------------------------------------------------------------- BRRI ----
BRRI_MAP = {
    "Healthy": "Healthy",
    "Rice Blast": "Rice Blast",
    "Rice Tungro": "Tungro",
    "Leaf Scald": "Leaf Scald",
    # "Rice" intentionally absent -> EXCLUDED (ambiguous/unlabelled, see docstring).
    # "Insect", "Rice Leaffolder", "Rice Stripes" intentionally absent -> outside
    # the unified leaf-disease label space.
}

# ------------------------------------------------------------- Dhan-Shomadhan ----
# The bundled CSV spells several diseases incorrectly ("Browon Spot",
# "Shath Blight", "Rice Turgro", "Leaf Scaled"); normalise them here.
DHAN_MAP = {
    "Brown Spot": "Brown Spot",
    "Browon Spot": "Brown Spot",
    "Leaf Scald": "Leaf Scald",
    "Leaf Scaled": "Leaf Scald",
    "Rice Blast": "Rice Blast",
    "Rice Tungro": "Tungro",
    "Rice Turgro": "Tungro",
    "Sheath Blight": "Sheath Blight",
    "Shath Blight": "Sheath Blight",
}

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def iter_folder_dataset(base, mapping, dataset_name):
    """Yield index rows for a dataset stored as one folder per original class."""
    rows = []
    for original_label, unified in mapping.items():
        folder = os.path.join(base, original_label)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Expected class folder missing: {folder}")
        for fname in sorted(os.listdir(folder)):
            if os.path.splitext(fname)[1].lower() in IMG_EXTS:
                rows.append({
                    "path": os.path.join(folder, fname),
                    "dataset": dataset_name,
                    "original_label": original_label,
                    "unified_label": unified,
                })
    return rows


def iter_dhan_dataset(base):
    """Yield index rows for Dhan-Shomadhan using its own bundled metadata CSV."""
    csv_path = os.path.join(base, "Dhan-Shomadhan_picture_Information.csv")
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            # 'Diseases' values look like "Browon Spot(Feild Background)".
            raw = rec["Diseases"]
            disease = raw.split("(")[0].strip()
            unified = DHAN_MAP[disease]
            img_path = os.path.join(base, rec["pictureName"])
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"CSV lists a missing image: {img_path}")
            rows.append({
                "path": img_path,
                "dataset": "Dhan-Shomadhan",
                "original_label": raw,
                "unified_label": unified,
            })
    return rows


def make_figures(rows):
    """Class-distribution chart and a sample-image grid from the unified index."""
    os.makedirs(FIGURES, exist_ok=True)

    # --- class distribution, grouped by dataset -------------------------------
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["dataset"]][r["unified_label"]] += 1
    datasets = sorted(counts)
    x = range(len(UNIFIED_LABELS))
    width = 0.8 / len(datasets)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, ds in enumerate(datasets):
        vals = [counts[ds][lbl] for lbl in UNIFIED_LABELS]
        bars = ax.bar([xi + i * width for xi in x], vals, width=width, label=ds)
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks([xi + width * (len(datasets) - 1) / 2 for xi in x])
    ax.set_xticklabels(UNIFIED_LABELS, rotation=15, ha="right")
    ax.set_ylabel("Number of images")
    ax.set_title("Unified dataset: class distribution by source dataset")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "class_distribution.png"), dpi=200)
    plt.close(fig)

    # --- sample grid: one real image per (dataset, class) that exists ----------
    random.seed(42)
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["dataset"], r["unified_label"])].append(r["path"])
    fig, axes = plt.subplots(len(datasets), len(UNIFIED_LABELS),
                             figsize=(15, 2.6 * len(datasets)))
    for i, ds in enumerate(datasets):
        for j, lbl in enumerate(UNIFIED_LABELS):
            ax = axes[i][j]
            ax.axis("off")
            paths = by_key.get((ds, lbl))
            if paths:
                with Image.open(random.choice(paths)) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(f"{ds}\n{lbl}", fontsize=8)
            else:
                ax.set_title(f"{ds}\n{lbl}\n(not present)", fontsize=8, color="grey")
    fig.suptitle("Sample images from each source dataset (unified labels)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "sample_images.png"), dpi=150)
    plt.close(fig)


def main():
    rows = []
    rows += iter_folder_dataset(
        os.path.join(DATA, "riceleafbd", "Original Images"),
        RICELEAFBD_MAP, "RiceLeafBD")
    rows += iter_dhan_dataset(os.path.join(DATA, "dhan-shomadhan"))
    rows += iter_folder_dataset(
        os.path.join(DATA, "brri", "Rice Dataset", "Original Dataset"),
        BRRI_MAP, "BRRI")

    out = os.path.join(DATA, "index.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "dataset", "original_label", "unified_label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {out} with {len(rows)} rows")
    for ds in sorted({r['dataset'] for r in rows}):
        c = Counter(r["unified_label"] for r in rows if r["dataset"] == ds)
        print(f"  {ds}: {sum(c.values())} images -> {dict(sorted(c.items()))}")
    print(f"  TOTAL: {len(rows)} images")
    make_figures(rows)
    print("Wrote figures/class_distribution.png and figures/sample_images.png")


if __name__ == "__main__":
    main()
