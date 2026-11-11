"""Evaluation harness matching the proposal's three evaluation parts.

    python evaluate.py                  # synthetic test images
    python evaluate.py --real-test data/real_test    # ALSO evaluate on real held-out photos

Outputs (results/): confusion_matrix.png, results.md, results.json
"""
import argparse
import json
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix

import baseline
import expert
import synth
from classifier import CATEGORIES, ComponentClassifier, load_folder_dataset, MODEL_PATH
from scenarios import SCENARIOS

OUT = os.path.join(os.path.dirname(__file__), "results")
TEST_SEED = 424242          # disjoint from the training seed (0)


# ------------------------------------------------------ 1. pattern recognition
def eval_classifier(clf, per_class=100):
    sets = {}
    configs = [("upload (clean)", False, False),
               ("phone-screen capture", True, False),
               ("hard (clutter/occlusion/rotation)", True, True)]
    for k, (name, screen, hard) in enumerate(configs):
        rng = np.random.default_rng(TEST_SEED + k)
        imgs = [synth.generate(c, rng, screen=screen, hard=hard) for c in CATEGORIES for _ in range(per_class)]
        labels = [c for c in CATEGORIES for _ in range(per_class)]
        sets[name] = (imgs, labels)

    res, all_true, all_pred = {}, [], []
    for name, (imgs, labels) in sets.items():
        preds = [clf.predict(i) for i in imgs]
        yp = [p["category"] for p in preds]
        res[name] = {"n": len(labels), "accuracy": accuracy_score(labels, yp),
                     "rejected_as_unclear": float(np.mean([not p["accepted"] for p in preds]))}
        all_true += labels
        all_pred += yp

    cm = confusion_matrix(all_true, all_pred, labels=CATEGORIES)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), CATEGORIES)
    ax.set_yticks(range(4), CATEGORIES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (all synthetic test sets)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # unclear (heavily blurred) images should be rejected rather than guessed
    rng = np.random.default_rng(TEST_SEED + 7)
    blurred = [synth.blur_unclear(synth.generate(c, rng, screen=True)) for c in CATEGORIES for _ in range(50)]
    rej = float(np.mean([not clf.predict(b)["accepted"] for b in blurred]))
    sharp_ok = float(np.mean([clf.predict(i)["accepted"] for i in sets["phone-screen capture"][0]]))
    res["unclear (blurred) images"] = {"n": len(blurred), "rejection_rate": rej}
    res["clean images accepted (not wrongly rejected)"] = sharp_ok
    return res, cm.tolist()


def eval_real(clf, root):
    imgs, labels = load_folder_dataset(root)
    if not imgs:
        return None
    preds = [clf.predict(cv2.resize(i, (synth.W, synth.H))) for i in imgs]
    yp = [p["category"] for p in preds]
    cm = confusion_matrix(labels, yp, labels=CATEGORIES)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(4), CATEGORIES)
    ax.set_yticks(range(4), CATEGORIES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (REAL test photos)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix_real.png"), dpi=150)
    plt.close(fig)
    return {"n": len(labels), "accuracy": accuracy_score(labels, yp), "confusion": cm.tolist()}


# ------------------------------------------------------------ 2. expert system
def eval_expert():
    rows = []
    for s in SCENARIOS:
        rep = expert.check_build(s["build"], s["psu"])
        got = {f.rule: f.severity for f in rep.findings if f.severity in ("error", "warning", "info")}
        rows.append({
            "id": s["id"], "desc": s["desc"],
            "verdict": rep.verdict,
            "verdict_correct": (rep.verdict != "INCOMPATIBLE") == s["expect_compatible"],
            "issues_correct": got == s["expect_issues"],
            "complete_correct": rep.complete == s["expect_complete"],
            "expected_issues": s["expect_issues"], "found_issues": got,
        })
    return rows


# --------------------------------------------------------------- 3. baseline
def eval_baseline():
    rows = []
    for s in SCENARIOS:
        out = baseline.check(**s["build"])
        correct = (out == "compatible") == s["expect_compatible"] and out != "unknown"
        rows.append({"id": s["id"], "output": out, "correct": correct,
                     "explains": False, "can_use_photo": False})
    return rows


# --------------------------------------------------- end-to-end image pipeline
def eval_end_to_end(clf):
    """Every part in every scenario is 'photographed' (synthetic, phone-screen mode), classified,
    and the user is assumed to confirm the right model. Measures category identification."""
    rng = np.random.default_rng(TEST_SEED + 99)
    total = correct = rejected = 0
    wrong = []
    for s in SCENARIOS:
        for cat in s["build"]:
            img = synth.generate(cat, rng, screen=True)
            p = clf.predict(img)
            total += 1
            if not p["accepted"]:
                rejected += 1            # system would ask for a retake; counted separately
            elif p["category"] == cat:
                correct += 1
            else:
                wrong.append((s["id"], cat, p["category"]))
    return {"parts": total, "identified_correctly": correct, "rejected_retake": rejected,
            "misidentified": len(wrong), "misidentified_detail": wrong}


# ------------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-test", help="folder of real held-out photos: <category>/*.jpg")
    a = ap.parse_args()
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("No trained model. Run: python train.py")
    clf = ComponentClassifier.load()

    cls_res, cm = eval_classifier(clf)
    exp_rows, base_rows = eval_expert(), eval_baseline()
    e2e = eval_end_to_end(clf)
    real = eval_real(clf, a.real_test) if a.real_test else None

    n = len(SCENARIOS)
    exp_v = sum(r["verdict_correct"] for r in exp_rows)
    exp_i = sum(r["issues_correct"] for r in exp_rows)
    base_v = sum(r["correct"] for r in base_rows)
    base_unknown = sum(r["output"] == "unknown" for r in base_rows)
    summary = {
        "classifier": cls_res, "classifier_real": real, "expert": exp_rows, "baseline": base_rows,
        "end_to_end": e2e,
        "totals": {"scenarios": n, "pcvision_verdict_correct": exp_v, "pcvision_issues_exact": exp_i,
                   "baseline_correct": base_v, "baseline_unknown": base_unknown},
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    L = ["# PCVision evaluation results", "",
         "> Classifier numbers below are on SYNTHETIC images unless a real test set was supplied. "
         "They show the pipeline works; they are not valid evidence for your report.", "",
         "## 1. Pattern recognition (category classifier)", "",
         "| Test set | n | Accuracy | Rejected as unclear |", "|---|---|---|---|"]
    for k, v in cls_res.items():
        if isinstance(v, dict) and "accuracy" in v:
            L.append(f"| {k} | {v['n']} | {v['accuracy']:.1%} | {v['rejected_as_unclear']:.1%} |")
    L += ["", f"- Unclear (heavily blurred) images rejected instead of guessed: "
              f"**{cls_res['unclear (blurred) images']['rejection_rate']:.0%}** "
              f"(n={cls_res['unclear (blurred) images']['n']})",
          f"- Clean phone-screen images accepted (not wrongly rejected): "
          f"**{cls_res['clean images accepted (not wrongly rejected)']:.0%}**",
          "- Confusion matrix: `results/confusion_matrix.png`"]
    if real:
        L += ["", f"**Real test photos:** n={real['n']}, accuracy **{real['accuracy']:.1%}** "
                  "(`results/confusion_matrix_real.png`)"]
    L += ["", f"End-to-end: {e2e['identified_correctly']}/{e2e['parts']} scenario parts identified correctly, "
              f"{e2e['rejected_retake']} asked for retake, {e2e['misidentified']} misidentified.", "",
          "## 2. Expert system vs ground truth", "",
          "| ID | Scenario | PCVision verdict | Verdict OK | Issues exact | Baseline | Baseline OK |",
          "|---|---|---|---|---|---|---|"]
    for e, b in zip(exp_rows, base_rows):
        L.append(f"| {e['id']} | {e['desc']} | {e['verdict']} | {'yes' if e['verdict_correct'] else 'NO'} | "
                 f"{'yes' if e['issues_correct'] else 'NO'} | {b['output']} | {'yes' if b['correct'] else 'NO'} |")
    L += ["", "## 3. Baseline comparison", "",
          "| Capability | Baseline | PCVision |", "|---|---|---|",
          f"| Compatible/incompatible correct (n={n}) | {base_v}/{n} | {exp_v}/{n} |",
          f"| Failed to identify a part (`unknown`) | {base_unknown}/{n} | 0/{n} (fuzzy match + confirm step) |",
          f"| Exact set of issues identified (rule + severity) | 0/{n} (labels only) | {exp_i}/{n} |",
          "| Accepts photos | no | yes |",
          "| Explains the reason | no | yes (what / why / fix) |",
          "| Rules covered | 2 (socket, RAM type) | 12 (adds form factor, slots, capacity, speed, PCIe, PSU, OC, BIOS, display) |",
          "| Handles partial builds | no (`unknown`) | yes (reports which checks were skipped) |", "",
          "Caveat: scenario ground truth was written by the same author as the rules. "
          "Have a teammate verify each scenario against the official spec sheets for independent validation.", ""]
    with open(os.path.join(OUT, "results.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
