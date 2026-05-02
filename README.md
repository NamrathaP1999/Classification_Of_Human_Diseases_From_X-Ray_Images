<h1 align="center">Classification of Human Diseases from Chest X-Rays</h1>

<p align="center">
  <em>Deep learning classifier that categorizes chest X-rays into Pneumonia, COVID-19, Tuberculosis, and Normal using ResNet50 transfer learning, class-weight balancing, and modern regularization.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-3.0+-D00000?logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/ResNet50-transfer%20learning-blue" alt="ResNet50"/>
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"/>
  <img src="https://img.shields.io/badge/accuracy-81%25-brightgreen" alt="Accuracy"/>
</p>

---

## Overview

Chest X-ray imaging is one of the most widely used diagnostic tools for respiratory diseases. Automating triage with deep learning can support radiologists, reduce time-to-diagnosis, and improve access in resource-constrained settings.

This project fine-tunes **ResNet50** on ~6,300 chest X-ray images labeled across four clinically relevant classes:

- **Pneumonia**
- **COVID-19**
- **Tuberculosis**
- **Normal**

A complementary **tabular symptom model** is trained on the bundled symptom survey data so the two modalities can be compared side-by-side.

Originally developed as a **Group 6** Machine Learning final project.

---

## SMART Questions

1. How effectively can ResNet50 classify X-ray images into distinct disease categories?
2. Does balancing the dataset improve accuracy for underrepresented classes?
3. How does BatchNormalization + Dropout affect convergence and generalization?
4. Which metrics best represent success — accuracy alone, or F1 / per-class recall?
5. Can the model generalize beyond the training distribution?

---

## Datasets

### 1. Chest X-ray images (primary)
| | |
|---|---|
| **Source** | [Kaggle COVID-19 Chest X-Ray Dataset](https://www.kaggle.com/) |
| **Size** | 6,326 images across 4 classes |
| **Splits** | Train / Validation / Test with augmentation |
| **Tracked?** | No — large image set lives under `data/images/` locally (see `.gitignore`) |

### 2. Symptom survey (tabular, complementary)
| | |
|---|---|
| **File** | [`data/covid19_metadata.csv`](./data/covid19_metadata.csv) |
| **Rows** | 5,434 |
| **Features** | 13 binary symptom flags (Breathing Problem, Fever, Dry Cough, Sore Throat, Running Nose, Asthma, Chronic Lung Disease, Headache, Heart Disease, Diabetes, Hypertension, Fatigue, Gastrointestinal) |
| **Target** | `COVID-19` (Yes / No) |
| **Tracked?** | Yes — small enough to commit |

---

## Methodology

### Chest X-ray pipeline
1. **Preprocessing**
   - Resize to 224 × 224, ImageNet normalization
   - Augmentation: rotation, horizontal flip, zoom
2. **Model** — ResNet50 pretrained on ImageNet
   - Base layers frozen, custom classification head retrained
   - Head: GAP → Dense → BatchNorm → Dropout(0.5) → Dense(4, softmax)
3. **Training**
   - `compute_class_weight` to address class imbalance (Pneumonia is over-represented)
   - Early stopping on validation loss
4. **Evaluation** — accuracy, per-class precision/recall, confusion matrix

### Symptom tabular pipeline
- Binary feature engineering (already binary in source CSV)
- Classical ML baselines (logistic regression, random forest)
- Compared against the image model as a second modality

---

## Results

| Model / Setting | Accuracy | Notes |
|---|---|---|
| ResNet50 — vanilla head | **74.0%** | Underfitting on minority classes |
| + Dataset balancing (class weights) | **81.0%** | Significant fairness improvement |
| + BatchNormalization + Dropout | Stable convergence | Faster training, less overfit |
| Symptom tabular baseline | See notebook | Complementary modality |

**Key takeaway:** regularization (BatchNorm + Dropout) and class-weight balancing each contribute materially to the final 81% — ResNet50 transfer learning alone isn't sufficient on an imbalanced multi-class medical dataset.

---

## Repository Structure

```
Classification_Of_Human_Diseases_From_X-Ray_Images/
├── data/
│   └── covid19_metadata.csv         # Symptom tabular dataset
├── notebooks/
│   └── 01_disease_classification.ipynb  # End-to-end: image model + tabular model
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/NamrathaP1999/Classification_Of_Human_Diseases_From_X-Ray_Images.git
cd Classification_Of_Human_Diseases_From_X-Ray_Images

# Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Get the X-ray images (Kaggle)
# After authenticating with kaggle CLI, download and extract to data/images/
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data/
unzip -n data/covid19-radiography-database.zip -d data/images/

# Run the notebook
jupyter lab notebooks/01_disease_classification.ipynb
```

---

## Limitations

- **Dataset skew** — Pneumonia is over-represented; real-world class distributions differ by region and facility.
- **Domain shift** — models trained on one X-ray source may underperform on images from different machines or protocols.
- **Tabular symptom data is self-reported** and can be noisy or biased.
- **Not for clinical use.** This is an educational prototype, not a diagnostic tool.

---

## Future Work

- Grad-CAM / attention maps for radiologist-facing interpretability
- Multi-label output (patients with co-morbid conditions)
- Semi-supervised training on larger unlabeled X-ray corpora
- Fusion of the image and symptom modalities into a single joint predictor

---

## References

- He et al., *Deep Residual Learning for Image Recognition* (ResNet)
- Rahman et al., *COVID-19 Radiography Database* (Kaggle)
- Ioffe & Szegedy, *Batch Normalization*

---

## License

Released under the [MIT License](./LICENSE).
