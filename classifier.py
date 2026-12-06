
"""Custom K-Nearest Neighbors classifier for PC components.

Pipeline:
    Image preprocessing
    -> HOG, HSV histogram, and edge features
    -> Feature normalization
    -> Custom KNN classification
    -> Component category prediction

The KNN algorithm is implemented using NumPy,
without using an existing machine learning classifier.
"""

import glob
import os

import cv2
import joblib
import numpy as np
from skimage.feature import hog


CATEGORIES = ["cpu", "motherboard", "ram", "gpu"]

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "classifier.joblib"
)

SIZE = 128


def sharpness(img):
    """Measure image sharpness to detect blurry photos."""

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    height = max(
        1,
        int(320 * gray.shape[0] / gray.shape[1])
    )

    gray = cv2.resize(gray, (320, height))

    return float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )


def extract_features(img):
    """Extract shape, color, and edge features."""

    h, w = img.shape[:2]

    # Normalize image orientation
    if h > w:
        img = cv2.rotate(
            img,
            cv2.ROTATE_90_CLOCKWISE
        )

    # Resize image
    small = cv2.resize(
        img,
        (SIZE, SIZE),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2GRAY
    )

    # HOG shape features
    shape = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    # HSV color histogram
    hsv = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 4, 4],
        [0, 180, 0, 256, 0, 256]
    ).flatten()

    hist /= hist.sum() + 1e-9

    # Edge density
    edge_density = (
        cv2.Canny(gray, 80, 160).mean() / 255.0
    )

    # Combine all extracted features
    return np.concatenate(
        [shape, hist, [edge_density]]
    ).astype(np.float32)


def load_folder_dataset(root):
    """Load labeled images from category folders."""

    imgs = []
    labels = []

    for cat in CATEGORIES:
        files = []

        for ext in ("jpg", "jpeg", "png", "webp", "bmp"):
            files += glob.glob(
                os.path.join(root, cat, f"*.{ext}")
            )

            files += glob.glob(
                os.path.join(root, cat, f"*.{ext.upper()}")
            )

        for fp in sorted(set(files)):
            im = cv2.imread(fp)

            if im is not None:
                imgs.append(im)
                labels.append(cat)

    return imgs, labels


class ComponentClassifier:

    def __init__(
        self,
        threshold=0.60,
        min_sharpness=8.0,
        k=5
    ):
        if k < 1:
            raise ValueError("K must be at least 1.")

        self.k = k
        self.threshold = threshold
        self.min_sharpness = min_sharpness

        self.X_train = None
        self.y_train = None

        self.mean = None
        self.std = None

    def fit(self, images, labels):
        """Prepare labeled feature vectors for KNN."""

        if len(images) == 0:
            raise ValueError("No training images found.")

        if len(images) != len(labels):
            raise ValueError(
                "Images and labels must match."
            )

        if not set(labels).issubset(CATEGORIES):
            raise ValueError("Unknown component category.")

        # Extract image features
        X = np.stack([
            extract_features(img)
            for img in images
        ])

        # Calculate normalization values
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)

        # Prevent division by zero
        self.std[self.std < 1e-8] = 1.0

        # Normalize and store training features
        self.X_train = (
            (X - self.mean) / self.std
        )

        self.y_train = np.array(labels)

        return self

    def predict_proba(self, img):
        """Calculate KNN vote scores for each category."""

        if self.X_train is None:
            raise ValueError(
                "Classifier has not been trained."
            )

        # Extract features from the uploaded image
        features = extract_features(img)

        # Apply the same training normalization
        features = (
            (features - self.mean) / self.std
        )

        # STEP 1: Calculate Euclidean distances
        distances = np.sqrt(
            np.sum(
                (self.X_train - features) ** 2,
                axis=1
            )
        )

        # STEP 2: Find the K nearest neighbors
        k = min(self.k, len(self.X_train))

        nearest_indices = np.argsort(
            distances
        )[:k]

        # STEP 3: Retrieve their labels
        nearest_labels = self.y_train[
            nearest_indices
        ]

        # STEP 4: Count votes for each category
        votes = {
            category: 0
            for category in CATEGORIES
        }

        for label in nearest_labels:
            votes[label] += 1

        # STEP 5: Convert votes into agreement scores
        scores = {
            category: count / k
            for category, count in votes.items()
        }

        return scores

    def predict(self, img):
        """Predict the component and check uncertainty."""

        sharp = sharpness(img)

        probs = self.predict_proba(img)

        cat = max(probs, key=probs.get)

        conf = probs[cat]

        reason = ""

        # Reject blurry images
        if sharp < self.min_sharpness:
            reason = (
                "The image looks blurry. "
                "Try uploading a clearer photo."
            )

        # Reject uncertain or tied predictions
        elif (
            conf < self.threshold
            or list(probs.values()).count(conf) > 1
        ):
            reason = (
                "The classifier is uncertain. "
                "Try a clearer photo of a single component."
            )

        return {
            "category": cat,
            "confidence": conf,
            "probs": probs,
            "sharpness": sharp,
            "accepted": reason == "",
            "message": reason
        }

    def save(self, path=MODEL_PATH):
        """Save the classifier and its stored features."""

        os.makedirs(
            os.path.dirname(os.path.abspath(path)),
            exist_ok=True
        )

        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH):
        """Load a previously saved classifier."""

        model = joblib.load(path)

        if not hasattr(model, "X_train"):
            raise ValueError(
                "Old classifier detected. "
                "Run train.py to create the new KNN model."
            )

        return model
