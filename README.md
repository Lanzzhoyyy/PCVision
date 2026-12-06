# PCVision

**Intelligent hardware identification and compatibility advisor**

CMSC 170 final project by Lance Andrei E. Recla and Kyle Howard B. Senoy.

PCVision identifies a PC component from a photo and checks whether your chosen parts work together:

- **Pattern recognition:** a k-nearest-neighbors classifier we wrote ourselves recognises the category (CPU,
  motherboard, RAM or GPU).
- **Expert system:** a rule-based engine checks compatibility and explains every result.

The design, evaluation and analysis are in our short report (PDF, submitted separately). This README explains how
to install and run the system and how to reproduce our evaluation.

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Running the web app](#3-running-the-web-app)
4. [Command-line tools](#4-command-line-tools)
5. [Reproducing the evaluation](#5-reproducing-the-evaluation)
6. [Troubleshooting](#6-troubleshooting)
7. [Project structure](#7-project-structure)
8. [Data credits](#8-data-credits)

---

## 1. Requirements

- Python 3.10 or newer (tested on 3.13)
- A webcam (optional; you can upload photos instead)
- Chrome, Edge or Firefox

## 2. Installation

**Step 1. Get the code.** Clone the repository, or download it as a ZIP and extract it, then open a terminal in
the project folder.

```bash
git clone <repository URL>
cd PCVision
```

**Step 2. Create a virtual environment (recommended).**

Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

macOS or Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

**Step 3. Install the dependencies.**

```bash
pip install -r requirements.txt
```

**Step 4. Check the installation.** This trains the classifier on the photos already in `data/images/`. It takes
about 5 seconds.

```bash
python train.py --real data/images --no-synthetic
```

You should see output ending in:

```
Classifier saved successfully!
Algorithm: Custom KNN
K value: 5
Vote threshold: 0.6
Total training images: 591
Model: models/classifier.joblib
```

## 3. Running the web app

**Step 1. Start the server.**

```bash
python app.py
```

**Step 2. Open the app.** Go to http://127.0.0.1:5000 in your browser.

**Step 3. Show a component.** Use either option:
- **Webcam:** click **Start camera**, allow camera access, hold a phone showing the part's photo up to the
  webcam, and click **Capture**.
- **Upload:** click **Upload image** and choose a photo. Sample photos are in `data/real_test/`.

**Step 4. Confirm the part.** The app shows the predicted category and how strongly the neighbours agreed:
- If the prediction is wrong, change the category.
- If the photo is blurry or the classifier is unsure, the app asks for a clearer photo.

Then type part of the model name to filter the list, and select the exact model.

**Step 5. Add it to the build.** Click **Add to build**. Repeat steps 3 to 5 for each part. You don't need a
complete build.

**Step 6. Check compatibility.** Optionally enter your power supply wattage, then click **Check compatibility**.
Each finding shows what is wrong, why, and how to fix it. Checks that couldn't run because a part or spec is
missing are listed as skipped.

To stop the server, press `Ctrl + C` in the terminal.

## 4. Command-line tools

**Expert system.** Checks a build without the web app. Part names are fuzzy-matched, so loose typing works.

```bash
python expert.py --cpu "ryzen 5 5600x" --motherboard "ASUS PRIME B660M-A D4" --ram "Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200"
```

Options: `--cpu`, `--motherboard`, `--ram`, `--gpu`, `--psu <watts>`. Expected output starts with:

```
VERDICT: INCOMPATIBLE
[ERROR] R01 CPU socket: AMD Ryzen 5 5600X uses socket AM4, but ASUS PRIME B660M-A D4 has socket LGA1700.
```

**Baseline.** Asks for exact part names and prints only `compatible`, `incompatible` or `unknown`.

```bash
python baseline.py
```

**Training options.** `train.py` accepts these flags:

| Flag | Default | Meaning |
|---|---|---|
| `--real <folder>` | none | Folder of labelled photos (`<folder>/<category>/*.jpg`) |
| `--no-synthetic` | off | Train on real photos only (use this for our results) |
| `--k <n>` | 5 | Number of nearest neighbours |
| `--threshold <0-1>` | 0.60 | Share of neighbours that must agree before a prediction is accepted |
| `--augment <n>` | 0 | Extra phone-screen copies of each real photo |

## 5. Reproducing the evaluation

### Quick check

The repository already contains the prepared photos, the hardware catalog and the trained model. To repeat our
evaluation, run:

```bash
python evaluate.py
```

It takes about 10 seconds. You should get these headline results:

| Measure | Expected result |
|---|---|
| Our kNN, accuracy on the 149 held-out photos | 46.3% |
| scikit-learn kNN on the same features | 47.0% |
| Majority-class guess | 31.5% |
| Expert system, correct verdicts | 18/18 |
| Baseline, correct verdicts | 14/18 |

### Full rebuild from the raw data

To repeat everything from the original archives:

**Step 1. Move the existing photo split aside.** `prepare_dataset.py` refuses to overwrite an existing split so
old and new photos never mix.

```bash
mv data/images data/images_old
mv data/real_test data/real_test_old
```

(In Windows Command Prompt, use `move` instead of `mv`.)

**Step 2. Split the photos.** This extracts the CPU, GPU, motherboard and RAM photos from `pc_parts.zip`, removes
exact duplicates, and splits them 80/20 with seed 42.

```bash
python prepare_dataset.py
```

Expected: 591 training photos, 149 test photos, 25 duplicates removed.

**Step 3. Build the hardware catalog.** This reads `pc-part-dataset-main.zip` and writes
`data/hardware/catalog.json`.

```bash
python prepare_hardware.py
```

Expected: 961 CPUs, 4,957 motherboards, 8,077 RAM kits and 6,232 GPUs.

**Step 4. Train the classifier.**

```bash
python train.py --real data/images --no-synthetic
```

**Step 5. Run the evaluation.**

```bash
python evaluate.py
```

### What the evaluation does

| Part | What it measures |
|---|---|
| Classifier | Accuracy, per-category precision and recall, and the confusion matrix on the held-out photos; compared with scikit-learn's kNN and a majority-class guess |
| Classifier edge tests | Accuracy on the same photos shown on a simulated phone screen; share of heavily blurred photos refused |
| Expert system | The 18 scenarios in `scenarios.py` (normal, edge and failure cases); PCVision and the baseline compared against our hand-derived ground truth |

Results are written to `results/`:

| File | Contents |
|---|---|
| `results.md` | All result tables |
| `results.json` | The same results as data |
| `confusion_matrix.png` | Confusion matrix for the held-out photos |

### Reproducibility

Every step is deterministic, so running them again gives the same split, model and numbers:

- the photo split uses seed 42;
- the kNN has no randomness;
- the edge tests in `evaluate.py` use seed 2026.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `RuntimeError: data/images is not empty` | Move the old split aside first (section 5, step 1). |
| `No model found. Run: python train.py ...` | Train the classifier first (section 2, step 4). |
| `Old classifier detected` | The saved model is from an older version. Retrain with `python train.py --real data/images --no-synthetic`. |
| `data/real_test is empty` | Run `python prepare_dataset.py` (section 5, step 2). |
| Camera doesn't start | Allow camera access in the browser, and open the app at `http://127.0.0.1:5000` rather than another address. Or use Upload. |
| Port 5000 already in use | Close the other program using it, or change `port=5000` at the bottom of `app.py`. |
| `ModuleNotFoundError` | Activate the virtual environment, then run `pip install -r requirements.txt` again. |

## 7. Project structure

```
PCVision/
├── app.py                  Flask web app (routes for classify, parts search, compatibility check)
├── templates/index.html    Web page
├── static/                 Styles, script and images for the web page
├── classifier.py           Feature extraction and our kNN classifier
├── expert.py               Rule base, forward-chaining inference engine, explanations
├── kb.py                   Knowledge base and fuzzy name matching
├── hardware_specs.py       Fills in socket and RAM type for recognised CPU and board families
├── baseline.py             Baseline (exact names, two checks, no explanation)
├── train.py                Trains the kNN
├── evaluate.py             Runs the full evaluation
├── scenarios.py            The 18 expert-system test scenarios
├── synth.py                Phone-screen and blur effects for the edge tests
├── prepare_dataset.py      Builds the train/test photo split
├── prepare_hardware.py     Builds the hardware catalog
├── pc_parts.zip            Raw component photos
├── pc-part-dataset-main.zip  Raw hardware spec dataset
├── data/
│   ├── images/             Training photos (cpu, gpu, motherboard, ram)
│   ├── real_test/          Held-out test photos
│   └── hardware/catalog.json  Hardware catalog
├── models/classifier.joblib   Trained model
└── results/                Evaluation output
```

## 8. Data credits

- **Hardware specs:** *PC Part Dataset* by Doc Oliver, scraped from PCPartPicker (last updated July 23, 2025),
  MIT licence.
- **Component photos:** `pc_parts.zip`. TODO: add the dataset name, author, URL and licence.
