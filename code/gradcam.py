"""
gradcam.py — Grad-CAM explainability for the best trained model.

Grad-CAM (Selvaraju et al., ICCV 2017) weights the feature maps of the last
convolutional layer by the gradient of the predicted class score with respect
to those maps, producing a heatmap of the image regions that most influenced
the prediction. For MobileNetV2 the target layer is the final 1x1 conv inside
``features``; for EfficientNet-B0 it is likewise the final conv block.

Outputs in figures/:
  * gradcam_correct_panel.png   — 2 correctly classified test images per class,
                                  original + heatmap overlay side by side
  * gradcam_mistakes_panel.png  — misclassified test images (up to 12) with
                                  true vs predicted labels in the captions
  * gradcam/individual/*.png    — every generated overlay as a separate file

Usage:
  python gradcam.py --run-name combined_mobilenet_v2
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from train import DEVICE, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class GradCAM:
    """Minimal Grad-CAM for a torchvision MobileNetV2 / EfficientNet-B0."""

    def __init__(self, model, arch):
        self.model = model.eval()
        # Last convolutional layer of the backbone in both architectures.
        self.target = model.features[-1]
        self.acts, self.grads = None, None
        self.target.register_forward_hook(
            lambda m, i, o: setattr(self, "acts", o.detach()))
        self.target.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "grads", go[0].detach()))

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        scores = self.model(x)
        scores[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)      # channel weights
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear", align_corners=False)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam[0, 0].cpu().numpy()


def overlay(img_pil, cam):
    """Blend a heatmap (jet colormap) over the original image."""
    img = np.asarray(img_pil.resize((IMG_SIZE, IMG_SIZE))).astype(float) / 255.0
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.55 * img + 0.45 * heat, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--max-mistakes", type=int, default=12)
    args = ap.parse_args()

    ckpt = torch.load(os.path.join(ROOT, "models", f"{args.run_name}_best.pt"),
                      map_location=DEVICE)
    arch, labels = ckpt["arch"], ckpt["labels"]
    model = build_model(arch, len(labels)).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    cam_maker = GradCAM(model, arch)

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    with open(os.path.join(ROOT, "results", f"{args.run_name}_predictions.csv"),
              newline="", encoding="utf-8") as fh:
        preds = list(csv.DictReader(fh))

    # pick examples: N correct per class + the misclassified ones
    correct = {lbl: [r for r in preds if r["true_label"] == lbl
                     and r["predicted_label"] == lbl][:args.per_class]
               for lbl in labels}
    mistakes = [r for r in preds if r["true_label"] != r["predicted_label"]]
    mistakes = mistakes[:args.max_mistakes]
    print(f"Grad-CAM for {args.run_name}: "
          f"{sum(len(v) for v in correct.values())} correct examples, "
          f"{len(mistakes)} misclassified examples "
          f"(of {sum(1 for r in preds if r['true_label'] != r['predicted_label'])} total errors)")

    indiv_dir = os.path.join(ROOT, "figures", "gradcam", "individual")
    os.makedirs(indiv_dir, exist_ok=True)

    def render(row):
        with Image.open(row["path"]) as im:
            pil = im.convert("RGB")
        x = tf(pil).unsqueeze(0)
        pred_idx = labels.index(row["predicted_label"])
        return pil, overlay(pil, cam_maker(x, pred_idx))

    def panel(rows_with_titles, out_name, ncols=4):
        n = len(rows_with_titles)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols * 2,
                                 figsize=(3.2 * ncols * 2, 3.0 * nrows))
        axes = np.atleast_2d(axes)
        for k in range(nrows * ncols):
            ax_o, ax_c = axes.flat[2 * k], axes.flat[2 * k + 1]
            ax_o.axis("off"); ax_c.axis("off")
            if k < n:
                row, title = rows_with_titles[k]
                pil, ov = render(row)
                ax_o.imshow(pil.resize((IMG_SIZE, IMG_SIZE)))
                ax_c.imshow(ov)
                ax_o.set_title(title, fontsize=8)
                safe = os.path.basename(row["path"]).rsplit(".", 1)[0]
                plt.imsave(os.path.join(
                    indiv_dir, f"{row['true_label']}_as_{row['predicted_label']}_{safe}.png"), ov)
        fig.tight_layout()
        out = os.path.join(ROOT, "figures", out_name)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Wrote {out}")

    panel([(r, f"True: {lbl}  Pred: {lbl}")
           for lbl in labels for r in correct[lbl]],
          "gradcam_correct_panel.png", ncols=3)
    if mistakes:
        panel([(r, f"True: {r['true_label']}\nPred: {r['predicted_label']}")
               for r in mistakes],
              "gradcam_mistakes_panel.png", ncols=3)


if __name__ == "__main__":
    main()
