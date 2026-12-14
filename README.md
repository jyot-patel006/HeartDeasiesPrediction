# ❤️ Heart Disease Prediction: CardioPulse AI

A machine learning project that predicts the **risk of heart disease** from 13 clinical measurements. Five classification models are compared, and the best one, a **Decision Tree**, powers **CardioPulse AI**, an interactive **Streamlit** web app.

> ⚠️ **Disclaimer:** This project is for **educational purposes only**. It is not a medical device and must not replace diagnosis by a qualified doctor.

---

## ✨ Features

- Compares **5 ML classifiers** on the heart disease dataset
- **Decision Tree** model with **96.6% accuracy** on the test set
- **Streamlit web app (CardioPulse AI)** with three tabs:
  - 🏥 **Patient Assessment**: enter clinical values and get a high-risk or low-risk result with a probability
  - 📊 **Analytics**: compares the patient's blood pressure, cholesterol, blood sugar and heart rate with healthy ranges, and charts the model's **feature importances**
  - 📖 **About**: explains the ML pipeline and what each input means

---

## 📊 Dataset

**File:** `heart.csv.xlsx` (1,025 records, 13 features + 1 target, no missing values)

| Feature | Description |
|---------|-------------|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (0–3): typical angina, atypical angina, non-anginal pain, asymptomatic |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = yes, 0 = no) |
| `restecg` | Resting ECG result (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes, 0 = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (0–2) |
| `ca` | Number of major vessels colored by fluoroscopy (0–4) |
| `thal` | Thalassemia (0–3) |
| `target` | Diagnosis label (0 or 1) |

---

## 🧠 Model Training

The steps in `Heart.ipynb`:

1. Load the dataset and split it into features (`x`) and target (`y`)
2. **Train/test split:** 80/20 (`random_state=42`)
3. **Scale features** with `StandardScaler`
4. **Train and compare** five classifiers

### Results

| Model | Accuracy | F1 score |
|-------|:--------:|:--------:|
| Logistic Regression | 78.05% | 0.800 |
| Naive Bayes | 80.98% | 0.827 |
| K-Nearest Neighbors | 84.39% | 0.855 |
| SVM | 89.27% | 0.899 |
| **Decision Tree** ✅ | **96.59%** | **0.966** |

The Decision Tree performed best and is saved for the web app along with the scaler and the column order:

| File | Contents |
|------|----------|
| `DT_Heart.pkl` | Trained `DecisionTreeClassifier` |
| `scaler.pkl` | Fitted `StandardScaler` |
| `columns.pkl` | Feature column order |

---

## 🔄 How a Prediction Works

```text
Patient inputs (13 values)
        │
        ▼
Map form labels to codes (e.g. "Male" → 1, "Typical Angina" → 0)
        │
        ▼
StandardScaler (scaler.pkl)
        │
        ▼
DecisionTreeClassifier (DT_Heart.pkl)
        │
        ▼
Class 0 → 🚨 High heart disease risk
Class 1 → 💚 Low risk
```

---

## 📂 Project Structure

```text
HeartDeasiesPrediction/
├── heart.csv.xlsx     # Dataset
├── Heart.ipynb        # Data exploration, model comparison, model export
├── app.py             # Streamlit web app (CardioPulse AI)
├── DT_Heart.pkl       # Trained Decision Tree model
├── scaler.pkl         # Fitted StandardScaler
├── columns.pkl        # Feature column order
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or later

### 1. Clone the repository

```bash
git clone https://github.com/jyot-patel006/HeartDeasiesPrediction.git
cd HeartDeasiesPrediction
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn joblib streamlit openpyxl
```

### 3. Run the web app

The trained model files are already in the repo, so you can start right away:

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### 4. (Optional) Retrain the model

```bash
jupyter notebook Heart.ipynb
```

Run all cells to retrain the models and regenerate the `.pkl` files.

---

## 🔮 Future Improvements

- Use cross-validation for more reliable accuracy estimates
- Tune hyperparameters, such as tree depth, to reduce overfitting
- Try ensemble models such as Random Forest and XGBoost
- Deploy to Streamlit Community Cloud

---

## 🛠️ Tech Stack

Python · pandas · scikit-learn · joblib · Streamlit · Jupyter Notebook

## 👤 Author

**Jyot Patel**: [@jyot-patel006](https://github.com/jyot-patel006)
