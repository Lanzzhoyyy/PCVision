"""PCVision web app.   python app.py   ->   http://127.0.0.1:5000

Flow: capture (laptop webcam pointed at a phone screen) or upload an image
  -> classifier names the category -> user confirms the exact model
  -> add parts to the build -> expert system checks compatibility and explains.
"""
import os

import cv2
import numpy as np
from flask import Flask, jsonify, request, render_template

import expert
import kb
from classifier import MODEL_PATH, ComponentClassifier

app = Flask(__name__)
_clf = None


def get_classifier():
    global _clf
    if _clf is None:
        if not os.path.exists(MODEL_PATH):
            print("No trained model found; training on synthetic images (run train.py for real photos)...")
            import train
            imgs, labels = train.build_training_set()
            ComponentClassifier().fit(imgs, labels).save()
        _clf = ComponentClassifier.load()
    return _clf


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/parts")
def parts():
    cat = request.args.get("category", "")
    if cat not in kb.CATEGORIES:
        return jsonify(error="unknown category"), 400
    q = request.args.get("q", "").strip()
    names = [n for n, _ in kb.search(cat, q, 50)] if q else kb.list_parts(cat)
    return jsonify(parts=names)


@app.post("/api/classify")
def classify():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="no image"), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="could not read image"), 400
    pred = get_classifier().predict(img)
    pred["parts"] = kb.list_parts(pred["category"])
    return jsonify(pred)


@app.post("/api/check")
def check():
    data = request.get_json(force=True)
    report = expert.check_build(data.get("build", {}), data.get("psu_watts") or None)
    return jsonify(report.to_dict())



if __name__ == "__main__":
    get_classifier()
    app.run(host="127.0.0.1", port=5000, debug=False)
