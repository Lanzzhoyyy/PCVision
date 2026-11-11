"""Image classifier for PC component categories (pattern recognition part).

Classic pipeline (no deep learning framework needed):
    image -> orientation normalise -> 128x128 -> HOG (shape) + HSV histogram (colour)
          -> StandardScaler -> RBF SVM with probability estimates.

Two safety nets so the system does not guess on bad input:
    * blur check  (variance of the Laplacian)
    * confidence threshold on the top class probability
When either fails the prediction is marked `accepted=False` and the UI asks for a retake.
"""
import glob
import os

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CATEGORIES = ["cpu", "motherboard", "ram", "gpu"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "classifier.joblib")
SIZE = 128


def sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (320, int(320 * gray.shape[0] / gray.shape[1])))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_features(img):
    h, w = img.shape[:2]
    if h > w:                                              # long side horizontal
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist /= hist.sum() + 1e-9
    edge_density = cv2.Canny(gray, 80, 160).mean() / 255.0
    return np.concatenate([shape, hist, [edge_density]]).astype(np.float32)


def load_folder_dataset(root):
    """root/<category>/*.jpg|png|jpeg -> (images, labels). Missing folders are skipped."""
    imgs, labels = [], []
    for cat in CATEGORIES:
        files = []
        for ext in ("jpg", "jpeg", "png", "webp", "bmp"):
            files += glob.glob(os.path.join(root, cat, f"*.{ext}"))
            files += glob.glob(os.path.join(root, cat, f"*.{ext.upper()}"))
        for fp in sorted(files):
            im = cv2.imread(fp)
            if im is not None:
                imgs.append(im)
                labels.append(cat)
    return imgs, labels


class ComponentClassifier:
    def __init__(self, threshold=0.55, min_sharpness=8.0):
        self.threshold = threshold
        self.min_sharpness = min_sharpness
        self.pipe = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", C=10, gamma="scale"), method="sigmoid", cv=5, ensemble=False))

    def fit(self, images, labels):
        X = np.stack([extract_features(i) for i in images])
        self.pipe.fit(X, labels)
        return self

    def predict_proba(self, img):
        p = self.pipe.predict_proba(extract_features(img)[None])[0]
        return dict(zip(self.pipe.classes_, map(float, p)))

    def predict(self, img):
        sharp = sharpness(img)
        probs = self.predict_proba(img)
        cat = max(probs, key=probs.get)
        conf = probs[cat]
        reason = ""
        if sharp < self.min_sharpness:
            reason = "The image looks blurry. Hold the phone steady, move closer, and retake."
        elif conf < self.threshold:
            reason = "I'm not confident which component this is. Try a clearer, closer photo of a single part."
        return {"category": cat, "confidence": conf, "probs": probs, "sharpness": sharp,
                "accepted": reason == "", "message": reason}

    def save(self, path=MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH):
        return joblib.load(path)
