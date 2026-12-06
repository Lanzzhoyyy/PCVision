
"""Prepare and save the custom KNN component classifier.

Synthetic smoke test:
    python train.py --per-class 20

Real images only:
    python train.py --real data/images --no-synthetic

Custom K value:
    python train.py --real data/images --no-synthetic --k 7
"""

import argparse
from collections import Counter

import cv2
import numpy as np

import synth

from classifier import (
    CATEGORIES,
    ComponentClassifier,
    load_folder_dataset
)


def build_training_set(
    real_dir=None,
    per_class=150,
    use_synthetic=True,
    seed=0,
    aug_real=0
):
    imgs = []
    labels = []

    # Load real hardware photographs
    if real_dir:

        r_imgs, r_labels = load_folder_dataset(
            real_dir
        )

        if not r_imgs:
            raise ValueError(
                f"No real images found in {real_dir}"
            )

        rng = np.random.default_rng(seed + 99)

        for im, lb in zip(r_imgs, r_labels):

            # Preserve the original image
            imgs.append(im)
            labels.append(lb)

            # Optional image augmentation
            for _ in range(aug_real):

                resized = cv2.resize(
                    im,
                    (synth.W, synth.H)
                )

                augmented = synth.degrade(
                    synth.phone_screen(
                        resized,
                        rng,
                        1.0
                    ),
                    rng
                )

                imgs.append(augmented)
                labels.append(lb)

        print(f"Real images: {len(r_imgs)}")

        print(
            f"Augmented images: "
            f"{len(r_imgs) * aug_real}"
        )

    # Generate synthetic images if requested
    if use_synthetic:

        s_imgs, s_labels = synth.make_dataset(
            per_class,
            seed
        )

        imgs += s_imgs
        labels += s_labels

        print(
            f"Synthetic images: {len(s_imgs)}"
        )

    return imgs, labels


def main():

    ap = argparse.ArgumentParser(
        description="Train the custom KNN classifier."
    )

    ap.add_argument(
        "--real",
        help="Folder containing labeled real images"
    )

    ap.add_argument(
        "--per-class",
        type=int,
        default=150,
        help="Synthetic images per category"
    )

    ap.add_argument(
        "--no-synthetic",
        action="store_true",
        help="Disable synthetic training images"
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=0
    )

    ap.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of nearest neighbors"
    )

    ap.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Minimum KNN vote agreement"
    )

    ap.add_argument(
        "--augment",
        type=int,
        default=0,
        help="Augmented copies per real image"
    )

    a = ap.parse_args()

    if a.k < 1:
        ap.error("--k must be at least 1")

    if not 0 <= a.threshold <= 1:
        ap.error("--threshold must be between 0 and 1")

    if a.augment < 0 or a.per_class < 1:
        ap.error("Invalid image count")

    print("=" * 45)
    print("PCVision - Custom KNN Classifier")
    print("=" * 45)

    # Prepare the dataset
    try:
        imgs, labels = build_training_set(
            real_dir=a.real,
            per_class=a.per_class,
            use_synthetic=not a.no_synthetic,
            seed=a.seed,
            aug_real=a.augment
        )

    except ValueError as error:
        raise SystemExit(str(error))

    if not imgs:
        raise SystemExit(
            "No training images found."
        )

    # Display dataset distribution
    counts = Counter(labels)

    print("\nDataset distribution:")

    for category in CATEGORIES:
        print(
            f"  {category}: "
            f"{counts.get(category, 0)}"
        )

    missing = [
        category
        for category in CATEGORIES
        if counts.get(category, 0) == 0
    ]

    if missing:
        raise SystemExit(
            "Missing training categories: "
            + ", ".join(missing)
        )

    # Initialize custom classifier
    clf = ComponentClassifier(
        k=a.k,
        threshold=a.threshold
    )

    print("\nPreparing image features...")

    # Store normalized labeled feature vectors
    clf.fit(imgs, labels)

    # Save the classifier
    clf.save()

    print("\nClassifier saved successfully!")

    print(f"Algorithm: Custom KNN")
    print(f"K value: {a.k}")
    print(f"Vote threshold: {a.threshold}")
    print(f"Total training images: {len(imgs)}")
    print("Model: models/classifier.joblib")

    if not a.real:
        print(
            "\nWARNING: Synthetic images only. "
            "Use real hardware photos for final evaluation."
        )


if __name__ == "__main__":
    main()
