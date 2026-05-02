<h1 align="center">Classification of Human Diseases from Chest X-Rays</h1>

<p align="center">
  <em>A deep learning classifier that categorizes chest X-rays into Pneumonia, COVID-19, Tuberculosis, and Normal using ResNet50 transfer learning, class-weight balancing, and modern regularization, complemented by a tabular symptom model for cross-modality comparison.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-3.0+-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/ResNet50-transfer%20learning-2563EB?style=flat-square" alt="ResNet50"/>
  <img src="https://img.shields.io/badge/License-MIT-1F2937?style=flat-square" alt="License: MIT"/>
  <img src="https://img.shields.io/badge/Accuracy-81%25-10B981?style=flat-square" alt="Accuracy"/>
</p>

---

## Summary

Chest X-ray imaging is one of the most widely used diagnostic tools for respiratory disease. Automating triage with deep learning can support radiologists, reduce time-to-diagnosis, and improve access in resource-constrained settings.

This project fine-tunes **ResNet50** on ~6,300 chest X-rays labeled across four clinically relevant classes (Pneumonia, COVID-19, Tuberculosis, Normal). A complementary **symptom-based tabular classifier** is trained on a bundled survey dataset so the image and tabular modalities can be evaluated side-by-side.

Originally developed as a Machine Learning final project at The George Washington University.

---

## Architecture

```mermaid
flowchart LR
    subgraph Image[Image Modality]
        A1[Chest X-ray images<br/>~6,300 tiles] --> B1[Preprocessing<br/>resize 224x224,<br/>normalize, augment]
        B1 --> C1[ResNet50 backbone<br/>pretrained on ImageNet,<br/>frozen base]
        C1 --> D1[Custom head<br/>GAP + Dense +<br/>BatchNorm + Dropout]
        D1 --> E1[Softmax x 4 classes]
    end
    subgraph Tabular[Symptom Modality]
        A2[Symptom survey CSV<br/>5,434 rows x 13 binary features] --> B2[Feature pipeline]
        B2 --> C2[Logistic Regression<br/>and Random Forest]
        C2 --> E2[Binary COVID-19 prediction]
    end
    E1 --> F[Evaluation<br/>accuracy, per-class recall,<br/>confusion matrix]
    E2 --> F
```

---

## My Contributions

My specific work on this project:

- Built the **image preprocessing pipeline** with Keras `ImageDataGenerator` — resizing, normalization, and augmentation covering rotation, horizontal flip, and zoom, plus per-class data balancing via `compute_class_weight`.
- Implemented the **ResNet50 transfer learning model** — frozen ImageNet backbone, custom classification head (GAP + Dense + BatchNorm + Dropout(0.5) + Dense(4, softmax)), and the training loop with early stopping on validation loss.
- Ran the **regularization ablation** that moved accuracy from 74% (underfitting) to 81% — isolating the contributions of class-weight balancing, BatchNormalization, and Dropout separately.
- Built the **symptom-based tabular classifier** — feature engineering on the bundled `data/covid19_metadata.csv`, logistic regression and random forest baselines, and a side-by-side confusion matrix against the image model.
- Authored the project's **reproducibility stack** — `src/` layout, `requirements.txt` (TensorFlow primary, PyTorch optional), MIT license, Ruff linting in GitHub Actions, and Dependabot.

---

## SMART Questions

1. How effectively can ResNet50 classify X-ray images into distinct disease categories?
2. Does balancing the dataset improve classification accuracy for underrepresented classes?
3. How does the model change with the inclusion of BatchNormalization and Dropout?
4. What metrics best represent success — accuracy alone, or F1 / per-class recall?
5. Can the model generalize beyond the training distribution?

---

## Datasets

### Image dataset (primary)

| | |
|---|---|
| **Source** | Kaggle COVID-19 chest X-ray corpus |
| **Size** | ~6,326 images across 4 classes |
| **Splits** | Train / Validation / Test with augmentation |
| **Tracked?** | No — image data lives under `data/images/` locally and is `.gitignore`d |

### Tabular symptom dataset (complementary)

| | |
|---|---|
| **File** | [`data/covid19_metadata.csv`](./data/covid19_metadata.csv) |
| **Rows** | 5,434 |
| **Features** | 13 binary symptom flags (Breathing Problem, Fever, Dry Cough, Sore Throat, Running Nose, Asthma, Chronic Lung Disease, Headache, Heart Disease, Diabetes, Hypertension, Fatigue, Gastrointestinal) |
| **Target** | `COVID-19` in {Yes, No} |
| **Tracked?** | Yes — small enough to commit |

---

## Methodology

### Chest X-ray pipeline

1. **Preprocessing**
   - Resize to 224 x 224, ImageNet normalization.
   - Augmentation: rotation, horizontal flip, zoom.
2. **Model** — ResNet50 pretrained on ImageNet, base layers frozen.
   - Head: GAP -> Dense -> BatchNorm -> Dropout(0.5) -> Dense(4, softmax).
3. **Training**
   - `compute_class_weight` to address class imbalance (Pneumonia over-represented).
   - Early stopping on validation loss.
4. **Evaluation** — accuracy, per-class precision and recall, confusion matrix.

### Symptom tabular pipeline

- Direct feature use (already binary in source CSV).
- Classical ML baselines: logistic regression and random forest.
- Compared against the image model for a second-modality sanity check.

---

## Results

| Step | Accuracy | Notes |
|---|---|---|
| ResNet50 vanilla head | 74.0% | Underfitting on minority classes |
| + Class-weight balancing | 81.0% | Large fairness improvement |
| + BatchNorm + Dropout | Stable convergence | Faster training, less overfit |

**Takeaway:** regularization and class-weight balancing each contributed materially. ResNet50 transfer learning alone was not sufficient on an imbalanced multi-class medical dataset.

---

## Repository Structure

```
Classification_Of_Human_Diseases_From_X-Ray_Images/
|-- .github/
|   |-- workflows/lint.yml
|   `-- dependabot.yml
|-- data/
|   `-- covid19_metadata.csv
|-- notebooks/
|   `-- 01_disease_classification.ipynb
|-- pyproject.toml
|-- requirements.txt
|-- LICENSE
`-- README.md
```

---

## Quick Start

```bash
git clone https://github.com/NamrathaP1999/Classification_Of_Human_Diseases_From_X-Ray_Images.git
cd Classification_Of_Human_Diseases_From_X-Ray_Images

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Get the X-ray images (Kaggle)
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data/
unzip -n data/covid19-radiography-database.zip -d data/images/

jupyter lab notebooks/01_disease_classification.ipynb
```

---

## Data Engineering Notes

Aspects of this project that reflect data engineering discipline:

- **Mixed-modality registry** — images and tabular data are kept in separate, clearly documented subfolders (`data/images/` vs `data/covid19_metadata.csv`). The layout makes it straightforward to later register each modality with a feature store or metadata catalog.
- **Data contracts** — binary tabular data lives in git, bulky image data does not. Consumers know what to fetch and where to put it.
- **Reproducible environment** — minimum-version floors on TensorFlow, Keras, and supporting libraries; venv-based isolation; Ruff linting and format checks in CI.
- **Dependency hygiene** — Dependabot opens weekly pull requests for outdated pip packages and GitHub Actions.

A production deployment would add:
- Conversion of the Keras model to ONNX or TensorFlow Lite for low-latency inference.
- An orchestrator (Airflow, Dagster) running nightly retraining and drift monitoring.
- A model registry (MLflow) with per-class calibration metrics tracked over time.
- Grad-CAM explainability in the serving path so clinicians can audit predictions.

---

## Limitations

- **Dataset skew** — Pneumonia is over-represented; real-world class distributions differ by region and facility.
- **Domain shift** — models trained on one X-ray source may underperform on images from different machines or protocols.
- **Tabular symptom data is self-reported** and can be noisy or biased.
- **Not for clinical use.** This is an educational prototype, not a diagnostic tool.

---

## Future Work

- Grad-CAM and attention maps for radiologist-facing interpretability.
- Multi-label output for patients with co-morbid conditions.
- Semi-supervised training on larger unlabeled X-ray corpora.
- Fusion of the image and symptom modalities into a single joint predictor.

---

## References

- He et al., *Deep Residual Learning for Image Recognition* (ResNet)
- Rahman et al., *COVID-19 Radiography Database*
- Ioffe and Szegedy, *Batch Normalization*

---

## Attribution

This project was completed as a Machine Learning final project at The George Washington University (Group 6). My individual contributions are described in the section above.

Released under the [MIT License](./LICENSE).
