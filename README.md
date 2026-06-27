# 🫀 Heart Disease Risk Predictor

A clinical decision-support web app that predicts a patient's risk of heart disease using a **K-Nearest Neighbours classifier** trained on the UCI Heart Failure dataset. Built with **Python · scikit-learn · Streamlit**.

> ⚕️ **Disclaimer:** This tool is for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 📸 Screenshots

| Input Form | Prediction Result |
|:---:|:---:|
| ![Input Form](assets/screenshot_form.png) | ![Result](assets/screenshot_result.png) |

> Run the app locally to see it live — screenshots above show the full form and the high-risk/low-risk result card with confidence scores.

---

## ✨ Features

- **Risk prediction** — classifies patients as *high risk* or *low risk* for heart disease
- **Prediction probabilities** — displays confidence scores (Low Risk % vs High Risk %)
- **Visual risk gauge** — progress bar and metric cards for instant readability
- **Input validation** — catches out-of-range values before running the model
- **Feature summary** — collapsible table showing all submitted values for review
- **Modular codebase** — ML logic, validation, and UI are fully separated

---

## 🗂 Project Structure

```
heart-disease-predictor/
│
├── app.py                  # Streamlit UI (entry point)
├── model_evaluation.py     # Standalone script — reproduces all metrics
├── requirements.txt        # One-command dependency install
│
├── utils/
│   ├── model.py            # Artifact loading, preprocessing, inference
│   └── validation.py       # Input range validation
│
├── assets/
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── KNN_heart.pkl           # Trained KNN model
├── scaler.pkl              # StandardScaler fitted on training data
├── columns.pkl             # Expected feature columns (post one-hot encoding)
└── heart.csv               # Source dataset (download separately — see below)
```

---

## 📊 Dataset

| Property | Detail |
|---|---|
| **Name** | Heart Failure Prediction Dataset |
| **Source** | [Kaggle — fedesoriano](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) |
| **Samples** | 918 patients |
| **Features** | 11 clinical features |
| **Target** | `HeartDisease` (0 = No Disease, 1 = Disease) |
| **Class balance** | ~55% positive (heart disease), ~45% negative |

### Feature Descriptions

| Feature | Type | Description |
|---|---|---|
| `Age` | Numeric | Age of the patient (years) |
| `Sex` | Categorical | M = Male, F = Female |
| `ChestPainType` | Categorical | TA (Typical Angina), ATA (Atypical), NAP (Non-Anginal), ASY (Asymptomatic) |
| `RestingBP` | Numeric | Resting blood pressure (mm Hg) |
| `Cholesterol` | Numeric | Serum cholesterol (mg/dL) |
| `FastingBS` | Binary | Fasting blood sugar > 120 mg/dL (1 = Yes, 0 = No) |
| `RestingECG` | Categorical | Resting ECG result (Normal, ST, LVH) |
| `MaxHR` | Numeric | Maximum heart rate achieved (bpm) |
| `ExerciseAngina` | Categorical | Exercise-induced angina (Y / N) |
| `Oldpeak` | Numeric | ST depression induced by exercise (0–6) |
| `ST_Slope` | Categorical | Slope of peak exercise ST segment (Up, Flat, Down) |

---

## 🤖 Model Details

| Property | Value |
|---|---|
| **Algorithm** | K-Nearest Neighbours (KNN) |
| **Library** | scikit-learn 1.9.0 |
| **Neighbours (k)** | 5 |
| **Distance metric** | Minkowski (Euclidean) |
| **Preprocessing** | StandardScaler + one-hot encoding |
| **Train/Test split** | 80% / 20% (random_state=42) |

---

## 📈 Model Evaluation

Metrics computed on the held-out 20% test set.

### Classification Report

```
                  precision    recall  f1-score   support

No Heart Disease     0.85      0.82      0.84        79
   Heart Disease     0.86      0.89      0.87       105

        accuracy                         0.86       184
       macro avg     0.86      0.85      0.85       184
    weighted avg     0.86      0.86      0.86       184
```

### Confusion Matrix

![Confusion Matrix](assets/confusion_matrix.png)

### ROC Curve

![ROC Curve](assets/roc_curve.png)

> To regenerate these metrics with your own `heart.csv`, run:
> ```bash
> python model_evaluation.py
> ```

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.10 or higher
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/heart-disease-predictor.git
cd heart-disease-predictor
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

That's it — one command installs everything.

### 3. Run the app

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## 🔬 Reproducing Model Evaluation

1. Download `heart.csv` from [Kaggle](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) and place it in the project root.
2. Run:

```bash
python model_evaluation.py
```

This outputs:
- `evaluation_report.txt` — full classification report
- `assets/confusion_matrix.png` — confusion matrix heatmap
- `assets/roc_curve.png` — ROC curve with AUC score

---

## 🧠 How It Works

```
User fills form
       │
       ▼
Input validation (utils/validation.py)
       │
       ▼
One-hot encode categoricals → align to expected_columns
       │
       ▼
StandardScaler transform (scaler.pkl)
       │
       ▼
KNN predict + predict_proba (KNN_heart.pkl)
       │
       ▼
Display label + confidence scores in Streamlit UI
```

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| ML | scikit-learn, NumPy, pandas |
| UI | Streamlit |
| Serialization | joblib |
| Visualisation | Matplotlib |

---

## 📁 File Reference

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI — all widgets and result display |
| `utils/model.py` | `load_artifacts()`, `preprocess()`, `predict()` |
| `utils/validation.py` | `validate_inputs()` — range checks before prediction |
| `model_evaluation.py` | Standalone evaluation script (needs `heart.csv`) |
| `requirements.txt` | Pinned dependencies for reproducibility |
| `KNN_heart.pkl` | Serialised trained KNN model |
| `scaler.pkl` | Fitted StandardScaler |
| `columns.pkl` | Ordered list of feature columns used during training |

---

## 👤 Author

**Shivay Kapoor**  
[GitHub](https://github.com/your-username) · [LinkedIn](https://linkedin.com/in/your-username)

---

## 📜 License

This project is open-source under the [MIT License](LICENSE).
