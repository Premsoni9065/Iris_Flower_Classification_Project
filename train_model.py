"""
Iris Flower Classification - Model Training Pipeline
=====================================================
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_PATH = "model/iris_model.pkl"
SCALER_PATH = "model/iris_scaler.pkl"
DATA_PATH = "dataset/iris.csv"
SCREENSHOTS_DIR = "screenshots"

TARGET_NAMES = ["Setosa", "Versicolor", "Virginica"]
FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

PALETTE = {
    "Setosa": "#4CAF50",
    "Versicolor": "#2196F3",
    "Virginica": "#FF5722",
}

# ─────────────────────────────────────────────
# 1. DATA COLLECTION
# ─────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load the Iris dataset from Scikit-learn and return a Pandas DataFrame."""
    print("\n" + "="*60)
    print("  STEP 1: DATA COLLECTION")
    print("="*60)

    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=FEATURE_NAMES)
    df["species"] = iris.target
    df["species_name"] = df["species"].map(
        {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    )

    # Save to CSV
    os.makedirs("dataset", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"  ✔ Dataset saved → {DATA_PATH}")

    print(f"\n  Shape        : {df.shape}")
    print(f"\n  Sample Records (first 5):\n")
    print(df.head().to_string(index=False))
    print(f"\n  Dataset Info:\n")
    df.info()

    return df


# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────

def run_eda(df: pd.DataFrame) -> None:
    """Perform EDA and save visualisation charts to the screenshots folder."""
    print("\n" + "="*60)
    print("  STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*60)

    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

    # --- Missing values & duplicates ---
    print(f"\n  Missing values :\n{df.isnull().sum().to_string()}")
    print(f"\n  Duplicate rows : {df.duplicated().sum()}")

    # Drop duplicates (if any)
    before = len(df)
    df.drop_duplicates(inplace=True)
    if len(df) < before:
        print(f"  ⚠ Removed {before - len(df)} duplicate row(s).")

    # --- Descriptive statistics ---
    print(f"\n  Descriptive Statistics:\n")
    print(df[FEATURE_NAMES].describe().round(3).to_string())

    # --- Class distribution ---
    print(f"\n  Class Distribution:\n{df['species_name'].value_counts().to_string()}")

    _plot_class_distribution(df)
    _plot_pairplot(df)
    _plot_histograms(df)
    _plot_boxplots(df)
    _plot_correlation_heatmap(df)

    print(f"\n  ✔ EDA visualisations saved → {SCREENSHOTS_DIR}/")


def _plot_class_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["species_name"].value_counts()
    bars = ax.bar(counts.index, counts.values,
                  color=[PALETTE[s] for s in counts.index], width=0.5,
                  edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5,
                str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Class Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() + 10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{SCREENSHOTS_DIR}/class_distribution.png", dpi=150)
    plt.close(fig)


def _plot_pairplot(df: pd.DataFrame) -> None:
    g = sns.pairplot(
        df[FEATURE_NAMES + ["species_name"]],
        hue="species_name",
        palette=PALETTE,
        diag_kind="kde",
        plot_kws={"alpha": 0.7, "s": 40},
    )
    g.fig.suptitle("Pairplot — Iris Features", y=1.02, fontsize=14, fontweight="bold")
    g.fig.savefig(f"{SCREENSHOTS_DIR}/pairplot.png", dpi=120, bbox_inches="tight")
    plt.close(g.fig)


def _plot_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()
    for i, feat in enumerate(FEATURE_NAMES):
        for species, color in PALETTE.items():
            subset = df[df["species_name"] == species][feat]
            axes[i].hist(subset, bins=14, alpha=0.65, label=species,
                         color=color, edgecolor="white", linewidth=0.6)
        axes[i].set_title(feat.replace("_", " ").title(), fontsize=11, fontweight="bold")
        axes[i].set_xlabel("cm")
        axes[i].spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", fontsize=9)
    fig.suptitle("Feature Distributions by Species", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(f"{SCREENSHOTS_DIR}/histograms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_boxplots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()
    for i, feat in enumerate(FEATURE_NAMES):
        data_groups = [df[df["species_name"] == s][feat].values for s in TARGET_NAMES]
        bp = axes[i].boxplot(
            data_groups, patch_artist=True, notch=True,
            medianprops={"color": "white", "linewidth": 2},
        )
        for patch, color in zip(bp["boxes"], PALETTE.values()):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        axes[i].set_xticklabels(TARGET_NAMES)
        axes[i].set_title(feat.replace("_", " ").title(), fontsize=11, fontweight="bold")
        axes[i].set_ylabel("cm")
        axes[i].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Feature Boxplots by Species", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(f"{SCREENSHOTS_DIR}/boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(df: pd.DataFrame) -> None:
    corr = df[FEATURE_NAMES].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, ax=ax, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=-1, vmax=1, linewidths=0.5, linecolor="white",
        square=True, cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(f"{SCREENSHOTS_DIR}/correlation_heatmap.png", dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────
# 3. DATA PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """
    Encode labels, split into train/test, and apply StandardScaler.

    Returns
    -------
    X_train, X_test, y_train, y_test : numpy arrays
    scaler : fitted StandardScaler
    """
    print("\n" + "="*60)
    print("  STEP 3: DATA PREPROCESSING")
    print("="*60)

    X = df[FEATURE_NAMES].values
    y = df["species"].values           # already 0/1/2 — no extra encoding needed

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"\n  Train size  : {X_train.shape[0]} samples")
    print(f"  Test  size  : {X_test.shape[0]} samples")
    print(f"  Features    : {X_train.shape[1]}")

    # Save scaler
    os.makedirs("model", exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\n  ✔ Scaler saved → {SCALER_PATH}")

    return X_train, X_test, y_train, y_test, scaler


# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────

def get_models() -> dict:
    """Return a dictionary of classifiers to benchmark."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=200, random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", probability=True, random_state=RANDOM_STATE
        ),
        "Naive Bayes": GaussianNB(),
    }


def train_models(models: dict, X_train, y_train) -> dict:
    """Fit all models and return trained instances."""
    print("\n" + "="*60)
    print("  STEP 4: MODEL TRAINING")
    print("="*60)

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"  ✔ Trained : {name}")

    return trained


# ─────────────────────────────────────────────
# 5. MODEL EVALUATION
# ─────────────────────────────────────────────

def evaluate_models(
    trained: dict, X_train, X_test, y_train, y_test
) -> pd.DataFrame:
    """Evaluate all models and return a comparison DataFrame."""
    print("\n" + "="*60)
    print("  STEP 5: MODEL EVALUATION")
    print("="*60)

    rows = []
    for name, model in trained.items():
        y_pred = model.predict(X_test)

        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted"),
            "Recall": recall_score(y_test, y_pred, average="weighted"),
            "F1 Score": f1_score(y_test, y_pred, average="weighted"),
            "CV Mean": cv_scores.mean(),
            "CV Std": cv_scores.std(),
        })

        print(f"\n  ── {name} ──")
        print(classification_report(y_test, y_pred, target_names=TARGET_NAMES))

    results = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    results = results.reset_index(drop=True)

    print("\n  ═══ Performance Comparison Table ═══")
    print(results.round(4).to_string(index=False))

    _plot_model_comparison(results)
    _plot_confusion_matrices(trained, X_test, y_test)

    return results


def _plot_model_comparison(results: pd.DataFrame) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    x = np.arange(len(results))
    width = 0.2

    fig, ax = plt.subplots(figsize=(13, 6))
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#E91E63"]
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, results[metric], width, label=metric,
               color=color, alpha=0.85, edgecolor="white")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results["Model"], rotation=20, ha="right", fontsize=10)
    ax.set_ylim(0.8, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{SCREENSHOTS_DIR}/model_comparison.png", dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(trained: dict, X_test, y_test) -> None:
    n = len(trained)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 5))
    axes = axes.flatten()

    for idx, (name, model) in enumerate(trained.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(
            cm, ax=axes[idx], annot=True, fmt="d",
            cmap="Blues", xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES,
            linewidths=0.5, linecolor="white", cbar=False,
        )
        axes[idx].set_title(name, fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

    # Hide unused subplots
    for j in range(idx + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Confusion Matrices — All Models", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(f"{SCREENSHOTS_DIR}/confusion_matrices.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────
# 6. MODEL SELECTION & SAVING
# ─────────────────────────────────────────────

def select_and_save(trained: dict, results: pd.DataFrame) -> tuple:
    """Select best model by accuracy and persist it to disk."""
    print("\n" + "="*60)
    print("  STEP 6: MODEL SELECTION & SAVING")
    print("="*60)

    best_name = results.iloc[0]["Model"]
    best_acc = results.iloc[0]["Accuracy"]
    best_model = trained[best_name]

    print(f"\n  🏆 Best Model : {best_name}")
    print(f"     Accuracy   : {best_acc:.4f} ({best_acc*100:.2f}%)")

    os.makedirs("model", exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n  ✔ Model saved → {MODEL_PATH}")

    return best_model, best_name, best_acc


# ─────────────────────────────────────────────
# 7. PREDICTION SYSTEM
# ─────────────────────────────────────────────

def predict(
    model,
    scaler,
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
) -> dict:
    """
    Predict the Iris species for given measurements.

    Parameters
    ----------
    model   : trained sklearn estimator
    scaler  : fitted StandardScaler
    sepal_length, sepal_width, petal_length, petal_width : float (cm)

    Returns
    -------
    dict with 'species', 'confidence', 'probabilities'
    """
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]

    return {
        "species": TARGET_NAMES[prediction],
        "confidence": float(probabilities[prediction]),
        "probabilities": {
            name: float(prob)
            for name, prob in zip(TARGET_NAMES, probabilities)
        },
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "█"*60)
    print("  🌸  IRIS FLOWER CLASSIFICATION — TRAINING PIPELINE")
    print("█"*60)

    # Step 1 – Load data
    df = load_data()

    # Step 2 – EDA
    run_eda(df)

    # Step 3 – Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    # Step 4 – Train
    models = get_models()
    trained = train_models(models, X_train, y_train)

    # Step 5 – Evaluate
    results = evaluate_models(trained, X_train, X_test, y_train, y_test)

    # Step 6 – Select & save
    best_model, best_name, best_acc = select_and_save(trained, results)

    # Step 7 – Quick prediction demo
    print("\n" + "="*60)
    print("  STEP 7: PREDICTION DEMO")
    print("="*60)
    sample = predict(best_model, scaler,
                     sepal_length=5.1, sepal_width=3.5,
                     petal_length=1.4, petal_width=0.2)
    print(f"\n  Input  : SL=5.1, SW=3.5, PL=1.4, PW=0.2")
    print(f"  Result : {sample['species']}  (confidence {sample['confidence']*100:.1f}%)")
    print(f"  Probs  : { {k: f'{v:.3f}' for k,v in sample['probabilities'].items()} }")

    print("\n" + "█"*60)
    print("  ✅  PIPELINE COMPLETE")
    print("█"*60 + "\n")


if __name__ == "__main__":
    main()
