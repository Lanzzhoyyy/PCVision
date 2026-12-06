
"""Prepare the real PC component image dataset.

Splits labeled images into:
    80% training
    20% testing

Run:
    python prepare_dataset.py
"""

import zipfile
import random
import hashlib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

ZIP_PATH = BASE_DIR / "pc_parts.zip"

TRAIN_DIR = BASE_DIR / "data" / "images"
TEST_DIR = BASE_DIR / "data" / "real_test"

CATEGORIES = [
    "cpu",
    "motherboard",
    "ram",
    "gpu"
]

TRAIN_RATIO = 0.80
SEED = 42

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
)


def prepare_dataset():

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {ZIP_PATH}"
        )

    # Prevent mixing old and new dataset splits
    for folder in (TRAIN_DIR, TEST_DIR):
        if folder.exists() and any(folder.iterdir()):
            raise RuntimeError(
                f"{folder} is not empty. "
                "Move or remove the old dataset first."
            )

    rng = random.Random(SEED)

    total_train = 0
    total_test = 0
    total_duplicates = 0

    seen = set()

    print("=" * 45)
    print("PCVision - Dataset Preparation")
    print("=" * 45)

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:

        all_files = archive.namelist()

        for category in CATEGORIES:

            prefix = f"pc_parts/{category}/"

            files = sorted([
                name for name in all_files
                if name.startswith(prefix)
                and name.lower().endswith(
                    IMAGE_EXTENSIONS
                )
            ])

            # Remove exact duplicate images
            unique_files = []

            for filename in files:

                image_data = archive.read(filename)

                digest = hashlib.sha256(
                    image_data
                ).hexdigest()

                if digest in seen:
                    total_duplicates += 1
                    continue

                seen.add(digest)
                unique_files.append(filename)

            if len(unique_files) < 2:
                raise ValueError(
                    f"Not enough images for {category}"
                )

            # Randomize image order
            rng.shuffle(unique_files)

            split_index = int(
                len(unique_files) * TRAIN_RATIO
            )

            train_files = unique_files[:split_index]
            test_files = unique_files[split_index:]

            train_folder = TRAIN_DIR / category
            test_folder = TEST_DIR / category

            train_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            test_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save training images
            for filename in train_files:

                destination = (
                    train_folder / Path(filename).name
                )

                destination.write_bytes(
                    archive.read(filename)
                )

            # Save testing images
            for filename in test_files:

                destination = (
                    test_folder / Path(filename).name
                )

                destination.write_bytes(
                    archive.read(filename)
                )

            total_train += len(train_files)
            total_test += len(test_files)

            print(f"\n{category.upper()}")
            print(f"  Training: {len(train_files)}")
            print(f"  Testing:  {len(test_files)}")
            print(f"  Total:    {len(unique_files)}")

    print("\n" + "=" * 45)
    print("Dataset prepared successfully!")
    print(f"Training images: {total_train}")
    print(f"Testing images:  {total_test}")
    print(f"Duplicates removed: {total_duplicates}")
    print(f"Total images: {total_train + total_test}")
    print("=" * 45)


if __name__ == "__main__":
    prepare_dataset()
