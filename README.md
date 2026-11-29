# QuanTriage: A Clinically-Aware Quantum + Imaging Cancer Platform

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PennyLane](https://img.shields.io/badge/PennyLane-0.45-2b9e9e)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

<p align="center">
  <img src="assets/architecture.svg" alt="QuanTriage system architecture" width="860">
</p>

**QuanTriage** is a fully-local platform that combines **quantum machine learning**
([PennyLane](https://pennylane.ai/)) with **medical imaging** (PyTorch) across *multiple* cancers
and tasks, not just one dataset:

- **Diagnose**: a variational quantum classifier flags malignant vs. benign **breast** tumors.
- **Classify the type**: a multi-class quantum model identifies which of **five cancers** (breast,
  kidney, lung, prostate, colon) a gene-expression profile belongs to.
- **Localize**: a U-Net finds *where* a tumor is in real **brain MRI** and renders it in 3-D on the
  organ, down to clinical sub-regions.
- **Bring your own data**: a training studio trains the quantum model on any CSV you load (Kaggle, etc.).

Everything runs **locally and GPU-accelerated** (Apple-Silicon MPS); the quantum circuits run on
simulators or **real hardware** (IBM Quantum / AWS Braket). The whole system is mapped in the
[architecture](#architecture--how-it-all-fits-together) below.

And unlike most QML demos that stop at a single accuracy number, the classifiers are built to be
**clinically honest**:

1. **They know when they don't know.** Low-confidence cases are *referred to a doctor* instead of
   guessed (selective prediction / abstention).
2. **Tuned not to miss cancer.** The decision threshold treats a missed malignancy as far costlier
   than a false alarm (cost-sensitive thresholding).
3. **Stress-tested under quantum noise.** Models are re-evaluated on a noisy simulator that mimics
   real-device decoherence.
4. **They explain themselves.** Permutation importance shows which inputs drive each prediction.

🎬 **[Watch the 1-minute explainer](demo/QuanTriage_Explainer.mp4)**

---

## Architecture: how it all fits together

The diagram up top maps the whole system, four layers, top to bottom:

1. **Data sources**: three tabular feeds (the built-in breast-cancer set, the TCGA pan-cancer
   gene-expression set, and *any CSV you bring* from Kaggle) plus real **brain MRI with tumor
   masks** (Medical Segmentation Decathlon).
2. **Models: two families that meet in the middle.**
   - *Quantum ML* turns a feature vector into a prediction: a variational classifier (swappable
     **angle / amplitude / data-reuploading** encodings), a **5-class** version for tumor type, and
     a **PyTorch hybrid** that stacks classical layers with a quantum `TorchLayer`. Any of these
     runs on a simulator (`default.qubit`, fast `lightning.qubit`) or **real hardware** (IBM
     Quantum, AWS Braket) through one device switch.
   - *Medical imaging* answers *where*: a **2-D multi-modal U-Net** (4 MRI channels → tumor
     sub-regions) and a **3-D U-Net** (volumetric), both GPU-trained on Apple Silicon, plus
     radiomics and 3-D rendering of the tumor on the organ.
   - The **bridge** wires them together: radiomics extracted from a segmentation are angle-encoded
     straight into the quantum circuit.
3. **Interfaces**: a 6-tab **Streamlit app** for exploring every model, and a **live training
   studio** where you load your own data and watch epochs, model state, and checkpoints in real time.
4. **Outputs**: *what* (cancer type), *where* (localization), tumor **sub-regions**, an interactive
   **3-D tumor on the organ**, **selective prediction** (defer to a doctor when unsure), and honest
   metrics + saved checkpoints.

Everything is **local and GPU-accelerated** on the M5. It's a research/education platform, real
and capable, **not a validated medical device**.

---

## What is a variational quantum classifier?

```
 features ──▶ AngleEmbedding ──▶ StronglyEntanglingLayers ──▶  ⟨Z₀⟩  ──▶  p(class)
              (encode the data    (trainable rotation           (measure     = (1 − ⟨Z⟩)/2
               into qubit angles)  angles = the "weights")        qubit 0)
```

Classical data is *encoded* into a quantum state, an *entangling* circuit of trainable
rotations transforms it, and a single qubit measurement is read out as a probability. Training
adjusts the rotation angles by gradient descent (binary cross-entropy), the same idea as
training a tiny neural network, but the hidden layer is a set of entangled qubits.

The model is wrapped as a scikit-learn estimator, so it plugs directly into standard tooling
(`permutation_importance`, scoring, etc.) and into an honest side-by-side comparison with
classical baselines.

---

## Quickstart

```bash
cd quantum-ml-pennylane
python3.12 -m venv .venv
.venv/bin/pip install -e ".[all]"     # installs the qml-oncology package + all extras
```

> Use **Python 3.12**: PennyLane does not yet ship wheels for 3.14.

Then pick any entry point, **no cancer is "the default":**

```bash
# classify the cancer TYPE: 5 tumor types from real genomics
.venv/bin/qml-oncology-multicancer

# localize a tumor on real brain MRI (multi-modal U-Net, GPU)
.venv/bin/python -m qml_oncology.segmentation.multimodal --n_volumes 60 --epochs 22

# bring your OWN data (Kaggle CSV) and train the quantum model live
.venv/bin/streamlit run studio.py

# compare encodings / hybrid / real-hardware path
.venv/bin/qml-oncology-quantum-advanced

# the clinically-honest breast-cancer DIAGNOSIS demo (binary)
.venv/bin/qml-oncology-breast

# explore everything in one interactive app
.venv/bin/streamlit run app.py
```

### Use it as a library (`qml-oncology` on PyPI)

The reusable formulations are published as the [`qml-oncology`](README_PYPI.md) package, so anyone
can build on the same methods:

```bash
pip install qml-oncology            # core: quantum classifiers + eval toolkit + datasets
pip install qml-oncology[imaging]   # + U-Nets, radiomics, 3-D rendering
pip install qml-oncology[all]       # everything
```

```python
from qml_oncology import FlexibleQuantumClassifier, cost_sensitive_threshold, selective_prediction
clf = FlexibleQuantumClassifier(encoding="reupload", n_qubits=6).fit(X_train, y_train)
```

Heavy dependencies (PyTorch, qiskit, nibabel, plotly) are optional extras, so the core install
stays lightweight. See [README_PYPI.md](README_PYPI.md) for the full library API.

### Interactive dashboard (GUI)

A [Streamlit](https://streamlit.io/) dashboard wraps the model in an interactive UI:

```bash
.venv/bin/streamlit run app.py
```

- **Predict a patient**: move sliders for real clinical measurements (or load an example
  malignant/benign patient) and get a live verdict: malignant, benign, or *refer to a doctor*.
- **Model performance**: quantum vs. classical metrics, confusion matrix, ROC, training curve.
- **Trust & robustness**: selective-prediction stats, noise-robustness and feature-importance charts.
- **3-D tumor scan**: a *real* brain-MRI volume with a radiologist-drawn tumor segmentation,
  reconstructed as a true 3-D surface (marching cubes), colored by MRI intensity, rotatable and
  animated, with the tumor's "state" quantified by real radiomics (volume, sphericity, elongation,
  intensity heterogeneity). This tab also **connects imaging to the quantum model**: the radiomics
  are angle-encoded into the quantum circuit (shown live), alongside a transparent rule-based risk
  indicator. A *valid* imaging-based quantum prediction needs training on a labeled radiomics
  dataset; see [imaging/quantum_imaging.py](imaging/quantum_imaging.py) (`QuantumRadiomicsClassifier`).
- **Cancer types**: trains the 5-type quantum classifier on the real TCGA pan-cancer data and
  shows accuracy vs. classical, per-type metrics, and an interactive confusion matrix.
- The sidebar's *cost-of-a-missed-cancer* and *confidence* sliders update everything live, so you
  can watch the sensitivity-vs-false-alarm tradeoff move in real time. The quantum circuit trains
  once (cached); interactions after that are instant.

<p align="center">
  <img src="assets/tumor_3d_preview.png" alt="Real 3-D tumor reconstruction" width="420">
</p>

> **Honest scope note.** The 3-D scan is a *real* segmentation rendered and quantified, not a
> stylized shape, but it is **not** a quantum prediction on the scan. The quantum model is the
> tabular diagnostic; linking it to imaging (classifying from radiomics/voxels) is the roadmap.
> Generate a standalone interactive version with `python imaging/tumor3d.py` (writes
> `results/tumor_3d.html`).

---

## Component: breast-cancer diagnosis (binary)

<p align="center">
  <img src="assets/thumbnail.png" alt="Breast-cancer triage classifier" width="440">
</p>

One of the platform's classifiers, a clinically-honest malignant/benign diagnosis. Run it with
`python src/main.py`. **Quantum vs. classical** on the held-out test set (default settings, seed 42):

| model | accuracy | sensitivity | specificity | AUC |
|---|---|---|---|---|
| quantum (thr 0.50) | 0.930 | 0.849 | 0.978 | 0.991 |
| **quantum (cost-tuned, thr 0.27)** | 0.909 | **1.000** | 0.856 | 0.991 |
| logistic regression | 0.965 | 0.925 | 0.989 | 0.997 |
| SVM (RBF) | 0.958 | 0.906 | 0.989 | 0.997 |

After cost-sensitive tuning the quantum model **catches every malignancy in the test set
(0 missed cancers)**, trading a handful of false alarms for safety, the right call for a
screening tool. Classical baselines still win slightly on raw accuracy, which the project
reports honestly: quantum ML is competitive here, not yet superior.

**Selective prediction:** at a 0.85 confidence cutoff the model decides ~59% of cases with
**100% accuracy on the cases it keeps**, and refers the rest to a human.

**Noise robustness:** accuracy degrades gracefully (≈0.92 → 0.74) as depolarizing noise
increases, useful intuition for what real hardware would cost you.

Your exact numbers will vary with the flags and seed.

---

## Results gallery

| | |
|---|---|
| **Cost-tuned to catch every cancer** | **Refers uncertain cases to a doctor** |
| ![confusion matrix](assets/confusion_matrix.png) | ![selective prediction](assets/selective_prediction.png) |
| **Quantum vs. classical (ROC)** | **Survives quantum noise** |
| ![roc](assets/roc_curve.png) | ![noise robustness](assets/noise_robustness.png) |
| **Explains which measurements matter** | **Trains in seconds** |
| ![feature importance](assets/feature_importance.png) | ![training curve](assets/training_curve.png) |

---

## Cancer-type classification: 5 tumor types

The pipeline isn't limited to one cancer. A small **dataset registry**
([src/datasets.py](src/datasets.py)) runs the quantum approach on multiple real datasets, and a
**multi-class quantum classifier** ([src/multiclass_model.py](src/multiclass_model.py)) classifies
*which* of several tumor types a sample is:

```bash
.venv/bin/python src/multicancer.py                      # pan-cancer, 5 tumor types
.venv/bin/python src/multicancer.py --dataset breast_cancer
```

On the **TCGA pan-cancer RNA-seq** dataset (801 gene-expression profiles, downloaded on first
use), it classifies into five real tumor types: **breast (BRCA), kidney (KIRC), lung (LUAD),
prostate (PRAD), colon (COAD)**. It reaches **~89% accuracy** across all five (classical baseline
~0.99). Two details that mattered:

- **Per-class feature selection**: a global ANOVA F-test starves the smallest class (colon) of
  marker genes; selecting genes per tumor type (one-vs-rest) is what lets colon be classified at all.
- **Tempered class weighting**: softens the breast/colon imbalance without collapsing the model.

<p align="center">
  <img src="assets/multicancer_confusion.png" alt="Multi-cancer confusion matrix" width="520">
</p>

Colon remains the hardest type (smallest sample, transcriptomically close to the other
adenocarcinomas), an honest limitation the confusion matrix makes plain.

---

## Live training studio: train on your own (Kaggle) data

A dedicated app ([studio.py](studio.py)) to **bring your own CSV and train the quantum classifier
live**:

```bash
.venv/bin/streamlit run studio.py
```

Upload a dataset (e.g. from Kaggle), pick the target column, and watch **every epoch**: loss and
accuracy curves, the **live state of the model** (weight norm, per-layer stats, the circuit), then
see test metrics, a confusion matrix, and **download a checkpoint**. Binary vs. multi-class is
auto-detected. The same `on_epoch` hook and `save_checkpoint`/`load_checkpoint` live on the
quantum estimators in [src/quantum_model.py](src/quantum_model.py).

---

## Tumor localization: *where* is the cancer (U-Net, GPU-accelerated)

Classification says *what*; localization says *where*. A **2-D U-Net**
([segmentation/unet.py](segmentation/unet.py)) is trained to produce a per-pixel tumor mask, then
predicted masks flow into the 3-D renderer. It trains on the GPU via PyTorch's **Metal (MPS)
backend on Apple Silicon**: on an M5 a synthetic pipeline check hits **Dice 0.998 in ~16 s**.

```bash
# validate the pipeline on synthetic data (no download needed)
python segmentation/train_seg.py --epochs 25
python segmentation/predict_seg.py          # writes assets/segmentation_demo.png

# train on real MRI: Medical Segmentation Decathlon brain-tumour volumes:
python segmentation/train_seg.py --msd_root data_cache/msd/Task01_BrainTumour --n_volumes 60 --epochs 30

# or any images + masks folders (e.g. a Kaggle dataset):
python segmentation/train_seg.py --images_dir path/to/images --masks_dir path/to/masks --epochs 40
```

There's also a **live "Localization (train)" tab** in the Streamlit app: pick the data source,
hit train, and watch loss + Dice update per epoch on the GPU, then see predicted masks.
[segmentation/msd_data.py](segmentation/msd_data.py) turns the 3-D multimodal MSD volumes into
2-D FLAIR slices with binary tumor masks.

Trained on **real brain MRI** (Medical Segmentation Decathlon, 50 volumes → 1,032 slices, 18
epochs, ~2 min on an M5 GPU) it reaches **val Dice 0.755**, and **Dice 0.845 on a fully held-out
case** the model never saw:

<p align="center">
  <img src="assets/msd_prediction.png" alt="Real MRI tumor localization" width="440">
  <img src="assets/msd_tumor_on_organ.png" alt="Predicted tumor on the brain" width="340">
</p>

The U-Net's predicted mask (right column) closely matches the radiologist ground truth (middle),
and the predicted tumor renders **on the organ**: translucent brain + the located tumor, so you
see *where* it sits, interactive and rotatable in the app.

### Multi-modal, multi-class sub-region segmentation

Scaling up to **all four MRI modalities** (FLAIR + T1 + T1ce + T2) and **multi-class output** -
the clinical BraTS sub-regions, via [segmentation/multimodal.py](segmentation/multimodal.py):

```bash
python segmentation/multimodal.py --n_volumes 60 --epochs 22
```

On real MRI (60 volumes, ~3 min on M5 GPU) it reaches validation Dice **WT 0.857 · TC 0.712 ·
ET 0.751**, and on a fully held-out case **WT 0.910 · TC 0.856 · ET 0.851**: at the ~0.90
whole-tumor mark:

<p align="center">
  <img src="assets/msd_multimodal_prediction.png" alt="Multi-modal sub-region segmentation" width="460">
</p>

It separates **edema (green), non-enhancing (yellow), and enhancing (red)** tumor, the regions
clinicians actually distinguish. Shipped as `models/unet_multimodal_brats.pt`.

### Full 3-D U-Net (volumetric)

The capstone: a **3-D U-Net** ([segmentation/unet3d.py](segmentation/unet3d.py)) with volumetric
convolutions that sees whole sub-volumes and learns through-plane context, trained on 3-D patches
with sliding-window validation ([segmentation/train3d.py](segmentation/train3d.py)), also on the
M5 GPU (MPS handles `Conv3d`).

```bash
python segmentation/train3d.py --n_volumes 30 --epochs 12
```

**Result (trained to convergence, 32 volumes × 16 epochs, ~50 min on M5 GPU):**
**val WT 0.860 · TC 0.794 · ET 0.734**: on par with the 2-D model on whole-tumor and **better on
tumor core** (0.794 vs 0.712). On a fully held-out case it reaches **TC 0.915 · ET 0.877**:

<p align="center">
  <img src="assets/unet3d_prediction.png" alt="3-D U-Net predicted tumor" width="360">
</p>

The volumetric model sees through-plane context, so it's especially strong on the inner tumor
sub-regions. Shipped as `models/unet3d_brats.pt`. (Earlier this model was undertrained from an
interrupted run; trained to completion it is now competitive with the 2-D model, and better on the
core/enhancing sub-regions.)

- [segmentation/seg_data.py](segmentation/seg_data.py), flexible `images/ + masks/` loader (the
  common Kaggle layout) plus a synthetic generator for pipeline validation.
- [segmentation/train_seg.py](segmentation/train_seg.py), MPS-accelerated training with **live
  per-epoch loss + Dice** and best-checkpoint saving.
- [segmentation/predict_seg.py](segmentation/predict_seg.py), inference, whole-volume
  segmentation, and a 3-D render of the **predicted** tumor.

> **Honest status.** This is **real** localization on **real** MRI (Dice 0.845 on a held-out case)
>, but a lightweight 2-D FLAIR-only U-Net on 50 volumes. State-of-the-art whole-tumor Dice (~0.90)
> uses full 3-D models, all four MRI modalities, and the whole dataset; scaling up is
> straightforward with the same code. The synthetic check (`assets/segmentation_demo.png`, Dice
> 0.998) just validates the pipeline. **Not a medical device.**

---

## Reading the output

The run prints a full console report and writes artifacts to `results/`:

| file | what it shows |
|---|---|
| `training_curve.png` | loss ↓ and train accuracy ↑ over epochs |
| `roc_curve.png` | ROC for quantum vs. each classical baseline |
| `confusion_matrix.png` | quantum confusion matrix at the cost-tuned threshold |
| `selective_prediction.png` | risk–coverage curve: accuracy rises as the model abstains more |
| `noise_robustness.png` | accuracy & sensitivity vs. quantum-noise strength |
| `feature_importance.png` | which measurements the model relies on |
| `metrics.json` | every number above, machine-readable |

---

## Project layout

An installable `src`-layout package (`pip install qml-oncology`):

```
src/qml_oncology/
├── __init__.py            core public API (quantum classifiers + eval toolkit + datasets)
├── quantum/
│   ├── classifier.py      variational circuit, sklearn-style estimator, + noisy variant
│   ├── multiclass.py      multi-class quantum classifier (N tumor types)
│   ├── flexible.py        swappable encodings (angle/amplitude/reupload) + device factory
│   └── hybrid.py          PyTorch hybrid (classical layers + quantum TorchLayer)
├── evaluation.py          cost threshold, selective prediction, noise robustness, importance, plots
├── baselines.py           classical logistic regression + RBF SVM baselines
├── data/
│   ├── breast.py          breast-cancer loader (named features, scaling, split)
│   └── datasets.py        registry of real cancer datasets (breast + pan-cancer RNA-seq)
├── imaging/
│   ├── tumor3d.py         real MRI + segmentation -> interactive animated 3-D render
│   └── bridge.py          imaging radiomics -> quantum circuit (+ trainable head)
├── segmentation/
│   ├── unet.py / unet3d.py    2-D and 3-D U-Nets for tumor localization
│   ├── seg_data.py / msd_data.py / multimodal.py   dataset loaders (Kaggle + MSD MRI)
│   ├── train_seg.py / train3d.py   GPU (MPS) training with live epochs + Dice
│   └── predict_seg.py / localize_msd.py   inference + 3-D render of predictions
└── examples/              runnable demos (also exposed as qml-oncology-* console scripts)
app.py / studio.py         Streamlit apps (live dashboard + bring-your-own-data training studio)
pyproject.toml             package metadata + extras (imaging / hardware / app / dev / all)
tests/                     pytest suite for the evaluation toolkit (run in CI)
```

Run the tests with `pip install -e ".[dev]" && pytest`.

**Data note:** scikit-learn encodes the target as malignant=0/benign=1; we relabel so
**malignant = 1 (positive class)**, which makes "sensitivity/recall" mean "fraction of real
cancers caught." We use feature *selection* (not PCA) so the inputs stay human-readable named
measurements, keeping the interpretability step clinically meaningful.

---

## Extending it: *implemented*

All of these are built and runnable, not just suggestions
([src/quantum_flexible.py](src/quantum_flexible.py), [src/hybrid_torch.py](src/hybrid_torch.py),
[src/quantum_advanced.py](src/quantum_advanced.py)):

```bash
.venv/bin/python src/quantum_advanced.py    # runs all four, side by side
```

| Extension | How | Example result (breast cancer) |
|---|---|---|
| **Bigger model** | `FlexibleQuantumClassifier(n_qubits=8, n_layers=6, device="lightning.qubit")` | 0.944 (fast C++ sim) |
| **Encodings / ansätze** | `encoding="angle" \| "amplitude" \| "reupload"` | angle 0.916 · **re-uploading 0.951** · amplitude 0.629 |
| **Real quantum hardware** | `model.predict_on_device(X, "qiskit.remote"/"braket.aws.qubit", shots=1024)` | runs on `qiskit.aer` (1024 shots) 0.900 |
| **PyTorch hybrid** | `HybridQuantumClassifier`, Linear → quantum `TorchLayer` → Linear | **0.972** |

- **Data re-uploading** (re-embed the data between trainable layers, Pérez-Salinas et al. 2020) is
  more expressive and here beats plain angle encoding.
- **`make_device`** ([src/quantum_flexible.py](src/quantum_flexible.py)) is the single switch from
  simulator to real hardware: train on `lightning.qubit`, then `predict_on_device(..., "qiskit.remote",
  backend="ibm_brisbane", token=...)` for **IBM Quantum**, or `"braket.aws.qubit"` for **AWS Braket**
  (each needs your own credentials; the code path is identical).
- The **training studio** ([studio.py](studio.py)) exposes the encoding and device choices in its UI.

---

## Disclaimer

This is an educational research project, **not a medical device**. It must not be used for
real diagnosis or clinical decisions.
