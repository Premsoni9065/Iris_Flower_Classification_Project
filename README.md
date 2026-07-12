# 🌸 Iris Flower Classification

> An end-to-end Machine Learning project that classifies Iris flowers into three species using six different algorithms, with a professional Streamlit web interface.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Project Overview

This project builds a complete **Machine Learning classification pipeline** for the famous Iris dataset. It trains, evaluates, and selects the best model from six algorithms, then serves predictions through a polished Streamlit web application.

**Predicted Classes:**
| Species | Colour | Avg Petal Length |
|---|---|---|
| *Iris Setosa* | 🟢 | 1.46 cm |
| *Iris Versicolor* | 🔵 | 4.26 cm |
| *Iris Virginica* | 🔴 | 5.55 cm |

---

## ✨ Features

- ✅ Automated training pipeline (`train_model.py`)
- ✅ 6 ML algorithms benchmarked side-by-side
- ✅ Full EDA with 5 chart types saved to disk
- ✅ Best model auto-selected and persisted via Joblib
- ✅ Live prediction with confidence scores and probability bars
- ✅ Multi-page Streamlit UI with responsive sidebar navigation
- ✅ PEP-8 compliant, fully documented source code

---

## 📁 Project Structure

```
Iris_Flower_Classification/
│
├── dataset/
│   └── iris.csv                # Auto-generated on first run
│
├── model/
│   ├── iris_model.pkl          # Best trained model (SVM)
│   └── iris_scaler.pkl         # Fitted StandardScaler
│
├── screenshots/
│   ├── class_distribution.png
│   ├── pairplot.png
│   ├── histograms.png
│   ├── boxplots.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   └── confusion_matrices.png
│
├── app.py                      # Streamlit web application
├── train_model.py              # ML training pipeline
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Information

| Property | Value |
|---|---|
| **Source** | UCI Machine Learning Repository (via Scikit-learn) |
| **Total Samples** | 150 |
| **Samples per Class** | 50 each |
| **Features** | Sepal Length, Sepal Width, Petal Length, Petal Width |
| **Target** | Species (Setosa / Versicolor / Virginica) |
| **Missing Values** | None |
| **Duplicate Rows** | 1 (auto-removed during preprocessing) |

---

## 🤖 Model Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Support Vector Machine** | **96.67%** | **0.9697** | **0.9667** | **0.9666** |
| Logistic Regression | 93.33% | 0.9333 | 0.9333 | 0.9333 |
| K-Nearest Neighbors | 93.33% | 0.9444 | 0.9333 | 0.9327 |
| Decision Tree | 93.33% | 0.9333 | 0.9333 | 0.9333 |
| Random Forest | 93.33% | 0.9333 | 0.9333 | 0.9333 |
| Naive Bayes | 93.33% | 0.9333 | 0.9333 | 0.9333 |

🏆 **Winner: Support Vector Machine (RBF kernel) — 96.67% accuracy**

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/iris-flower-classification.git
cd iris-flower-classification

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model
python train_model.py

# 5. Launch the web app
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 🚀 Deployment on Streamlit Community Cloud

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: Iris Flower Classifier"
git remote add origin https://github.com/<your-username>/iris-flower-classification.git
git push -u origin main
```

### Step 2 — Deploy
1. Go to [streamlit.io/cloud](https://streamlit.io/cloud) and sign in with GitHub
2. Click **"New app"**
3. Select your repository and set **Main file path** to `app.py`
4. Click **"Deploy!"**

> **Note:** Add a `packages.txt` if you need any system packages (usually not required for this project).

---

## 🖥️ Usage

### Web Application Pages

| Page | Description |
|---|---|
| 🔮 **Predict Species** | Adjust sliders → instant live prediction with confidence |
| 📊 **Dataset Overview** | Sample records, stats, class distribution, heatmap |
| 📈 **EDA Visualizations** | Pairplot, histograms, boxplots |
| 🏆 **Model Performance** | Comparison table, bar chart, confusion matrices |
| ℹ️ **About Project** | Tech stack, pipeline steps, deployment guide |

### Prediction via Python
```python
import joblib
import numpy as np

model  = joblib.load("model/iris_model.pkl")
scaler = joblib.load("model/iris_scaler.pkl")

features = np.array([[5.1, 3.5, 1.4, 0.2]])          # SL, SW, PL, PW
result   = model.predict(scaler.transform(features))   # → 0 (Setosa)
```

---

## 🔮 Future Improvements

- [ ] **Hyperparameter tuning** — GridSearchCV / RandomizedSearchCV
- [ ] **Image-based classification** — CNN on real flower photos
- [ ] **REST API** — FastAPI endpoint for programmatic predictions
- [ ] **SHAP explainability** — Feature importance per prediction
- [ ] **AutoML integration** — TPOT or auto-sklearn benchmarking
- [ ] **Extended species** — Retrain on larger flower datasets

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙋 Author
*** PREM KUMAR ***
Built as a **Data Science & Machine Learning portfolio project**.  
Feel free to fork, star ⭐, and contribute!
