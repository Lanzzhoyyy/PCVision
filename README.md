# PCVision: Intelligent Hardware Identification and Compatibility Advisor

CMSC 170 project prototype. A photo of a PC part (shown on a phone to the laptop webcam, or uploaded) goes through
an image classifier that names the **category**; the user confirms the exact **model**; a rule-based
**expert system** checks compatibility and explains every result.

```
image --> classifier (HOG + colour + SVM) --> category --> user confirms model
      --> specs from knowledge base --> forward-chaining rule engine --> verdict + what / why / fix
```

## Run it

```bash
pip install numpy scikit-learn scikit-image opencv-python flask matplotlib joblib pytest

python train.py          # trains on synthetic stand-in images (about 10 s); see "Real photos" below
python app.py            # open http://127.0.0.1:5000
python evaluate.py       # writes results/results.md, results.json, confusion_matrix.png
python -m pytest tests   # 22 tests
python baseline.py       # the proposal's baseline (type exact names, get a bare label)
python expert.py --cpu "Ryzen 5 5600X" --motherboard "ASUS PRIME B660M-A D4" --ram "Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200"
```

The webcam works from `localhost` in Chrome/Edge/Firefox (browser permission prompt). If the camera is unavailable, use Upload.

## Files

| File | Purpose |
|---|---|
| `kb.py` | Knowledge base: 10 CPUs, 9 motherboards, 9 RAM kits, 7 GPUs, plus fuzzy name matching |
| `expert.py` | Rule base (12 checks + 2 derive rules), forward-chaining inference engine, explanation/trace |
| `classifier.py` | Feature extraction, SVM classifier, blur and low-confidence rejection |
| `synth.py` | Synthetic stand-in image generator (phone-screen effect: bezel, moire, glare, perspective) |
| `train.py` | Training (real photos and/or synthetic) |
| `app.py` | Flask web app: capture/upload, confirm, build, check |
| `baseline.py` | Baseline from the proposal |
| `scenarios.py` | 16 test scenarios with ground truth |
| `evaluate.py` | Evaluation for the three parts of your proposal |

## Expert system

Facts live in a working memory (`cpu.socket`, `ram.type`, ...). The engine repeatedly fires any rule whose
required facts are present until nothing new fires (forward chaining). Two **derive rules** create new facts
(`platform.ram_official_mhz`, `build.est_power_w`) that later rules use, so chaining is real. Every finding records
the facts it used and gives **what** is wrong, **why**, and a **fix**. Rules that could not run because a part is
missing are listed as skipped (partial check) rather than silently passed.

| Rule | Check | Severity |
|---|---|---|
| R01 | CPU socket = motherboard socket | error |
| R02 / R03 | RAM generation supported by motherboard / by CPU | error |
| R04 | DIMM vs SODIMM | error |
| R05 / R06 | Module count vs slots / total capacity vs board max | error |
| R07 | RAM speed above CPU official speed | warning |
| R08 | GPU PCIe generation above slot generation | info |
| R09 | PSU below estimated load / below GPU recommendation | error / warning |
| R10 | Unlocked Intel K CPU on non-overclocking chipset | info |
| R11 | Board needs BIOS update for this CPU generation | warning |
| R12 | No iGPU and no graphics card | warning |

Verdict: `INCOMPATIBLE` (any error), `COMPATIBLE_WITH_NOTES` (warnings/info only), `COMPATIBLE`.

## IMPORTANT: things you must do before submitting

1. **Real photos.** This prototype was built without internet, so no real product photos were available. All
   accuracy numbers from `evaluate.py` are on **synthetic** images (crude drawings) and are **not valid for your
   report**. Collect real images and put them here:
   ```
   data/images/<cpu|motherboard|ram|gpu>/*.jpg        # training  (aim for 50+ per class)
   data/real_test/<cpu|motherboard|ram|gpu>/*.jpg     # held-out test (different images from training!)
   python train.py --real data/images --no-synthetic
   python evaluate.py --real-test data/real_test
   ```
   Real photos are automatically augmented with the phone-screen effect, so the model sees both input modes.
   Use the real confusion matrix (`results/confusion_matrix_real.png`) in your report. Also capture some of the
   test images through the actual phone-to-webcam path.
2. **Verify the knowledge base.** Spec values in `kb.py` were written from memory and not checked against official
   pages. Cross-check each part (Intel ARK, AMD, board vendor, GPU vendor) and fix errors. Your proposal requires
   manually verified specs anyway.
3. **Independent ground truth.** `scenarios.py` was written together with the rules, so 16/16 agreement shows the
   code matches the author's understanding, not that it is right. Have your partner verify each scenario
   against the spec sheets.
4. **Add more parts** (one dict entry each in `kb.py`) so your demo parts exist in the catalog.

## Known limitations (good material for the report)

- The classifier identifies the **category only**, not the exact model. The user confirms the model, as in the proposal.
- HOG/SVM is sensitive to heavy clutter, occlusion and extreme angles (accuracy drops on the "hard" set).
- Screen capture adds moire, glare and perspective; accuracy is lower than on direct uploads.
- Compatibility covers the listed rules only. It ignores case clearance, cooler height, cooler/socket mounts,
  VRM power limits, storage and exact BIOS versions. The power estimate (CPU + GPU TDP + 100 W) is a heuristic.
- Unclear images are rejected (blur check and confidence threshold) rather than guessed. Thresholds are in
  `classifier.py` and should be re-tuned on real photos.
