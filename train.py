"""Train the component classifier.

    python train.py                       # synthetic stand-in images only
    python train.py --real data/images    # real photos (data/images/<category>/*.jpg) + synthetic
    python train.py --real data/images --no-synthetic   # real photos only (recommended for your report)

Real photos are also augmented with the phone-screen/webcam effect so the model
sees both direct uploads and screen captures.
"""
import argparse

import cv2
import numpy as np

import synth
from classifier import ComponentClassifier, load_folder_dataset


def build_training_set(real_dir=None, per_class=150, use_synthetic=True, seed=0, aug_real=2):
    imgs, labels = [], []
    if real_dir:
        r_imgs, r_labels = load_folder_dataset(real_dir)
        rng = np.random.default_rng(seed + 99)
        for im, lb in zip(r_imgs, r_labels):
            im = cv2.resize(im, (synth.W, synth.H))
            imgs.append(im)
            labels.append(lb)
            for _ in range(aug_real):
                imgs.append(synth.degrade(synth.phone_screen(im, rng, 1.0), rng))
                labels.append(lb)
        print(f"real images: {len(r_imgs)} (+ augmented copies)")
    if use_synthetic:
        s_imgs, s_labels = synth.make_dataset(per_class, seed)
        imgs += s_imgs
        labels += s_labels
        print(f"synthetic images: {len(s_imgs)}")
    return imgs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", help="folder with <category>/ subfolders of real photos")
    ap.add_argument("--per-class", type=int, default=150, help="synthetic images per class")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    imgs, labels = build_training_set(a.real, a.per_class, not a.no_synthetic, a.seed)
    if not imgs:
        raise SystemExit("No training images found.")
    clf = ComponentClassifier().fit(imgs, labels)
    clf.save()
    print(f"trained on {len(imgs)} images -> models/classifier.joblib")


if __name__ == "__main__":
    main()
