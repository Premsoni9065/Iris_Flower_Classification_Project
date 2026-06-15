"""
Iris Flower Classification
=======================================================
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
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── global ── */
html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f2027, #203a43, #2c5364);
    color: #fff;
}
[data-testid="stSidebar"] * { color: #e0eafc !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label { color: #b0c8e8 !important; }

/* ── hero banner ── */
.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.hero h1 { color: #e0eafc; font-size: 2.6rem; margin: 0; }
.hero p  { color: #a0b4d0; font-size: 1.1rem; margin-top: .5rem; }

/* ── metric cards ── */
.metric-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    border-left: 5px solid;
}
.card-green  { border-color: #4CAF50; }
.card-blue   { border-color: #2196F3; }
.card-orange { border-color: #FF9800; }
.card-pink   { border-color: #E91E63; }
.metric-value { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
.metric-label { font-size: 0.85rem; color: #666; margin-top: .2rem; }

/* ── prediction box ── */
.pred-box {
    border-radius: 14px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
    box-shadow: 0 6px 20px rgba(0,0,0,0.12);
}
.pred-setosa     { background: linear-gradient(135deg, #e8f5e9, #c8e6c9); border: 2px solid #4CAF50; }
.pred-versicolor { background: linear-gradient(135deg, #e3f2fd, #bbdefb); border: 2px solid #2196F3; }
.pred-virginica  { background: linear-gradient(135deg, #fbe9e7, #ffccbc); border: 2px solid #FF5722; }
.pred-species { font-size: 2.2rem; font-weight: 800; margin: .5rem 0; }
.pred-conf    { font-size: 1.1rem; color: #444; }

/* ── section header ── */
.section-title {
    font-size: 1.5rem; font-weight: 700;
    color: #0f3460; border-bottom: 3px solid #e0eafc;
    padding-bottom: .4rem; margin: 1.5rem 0 1rem;
}

/* ── table ── */
.styled-table { border-collapse: collapse; width: 100%; }
.styled-table th { background: #0f3460; color: white; padding: .6rem 1rem; }
.styled-table td { padding: .5rem 1rem; border-bottom: 1px solid #eee; }
.styled-table tr:hover td { background: #f5f8ff; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
TARGET_NAMES = ["Setosa", "Versicolor", "Virginica"]
FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
PALETTE = {"Setosa": "#4CAF50", "Versicolor": "#2196F3", "Virginica": "#FF5722"}

SPECIES_INFO = {
    "Setosa": {
        "emoji": "🟢",
        "desc": "Iris Setosa is the most distinct species. It is easily separable from the other two due to its small petal size.",
        "habitat": "Found in Arctic and subarctic regions of Asia and Alaska.",
    },
    "Versicolor": {
        "emoji": "🔵",
        "desc": "Iris Versicolor, also called Blue Flag, has medium-sized petals and is often found in wetland environments.",
        "habitat": "Native to eastern North America, growing in marshes and wet meadows.",
    },
    "Virginica": {
        "emoji": "🔴",
        "desc": "Iris Virginica, the Virginia Iris, has the largest petals among the three species.",
        "habitat": "Found in swamps and marshes in the eastern United States.",
    },
}

MODEL_PATH = "model/iris_model.pkl"
SCALER_PATH = "model/iris_scaler.pkl"


# ─────────────────────────────────────────────
# CACHED HELPERS
# ─────────────────────────────────────────────

@st.cache_resource
def load_model_and_scaler():
    """Load the saved model and scaler, training if absent."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        st.warning("Model not found — running training pipeline…")
        os.system("python train_model.py")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_dataset() -> pd.DataFrame:
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=FEATURE_NAMES)
    df["species"] = iris.target
    df["species_name"] = df["species"].map(
        {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    )
    return df


def make_prediction(model, scaler, sl, sw, pl, pw) -> dict:
    features = np.array([[sl, sw, pl, pw]])
    scaled = scaler.transform(features)
    pred = model.predict(scaled)[0]
    probs = model.predict_proba(scaled)[0]
    return {
        "species": TARGET_NAMES[pred],
        "confidence": float(probs[pred]),
        "probabilities": {n: float(p) for n, p in zip(TARGET_NAMES, probs)},
    }


# ─────────────────────────────────────────────
# EDA PLOTS
# ─────────────────────────────────────────────

def plot_pairplot(df):
    fig = plt.figure(figsize=(9, 7))
    g = sns.pairplot(
        df[FEATURE_NAMES + ["species_name"]],
        hue="species_name", palette=PALETTE,
        diag_kind="kde", plot_kws={"alpha": 0.65, "s": 35},
    )
    return g.fig


def plot_histograms(df):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.flatten()
    for i, feat in enumerate(FEATURE_NAMES):
        for species, color in PALETTE.items():
            axes[i].hist(df[df["species_name"] == species][feat],
                         bins=14, alpha=0.65, label=species,
                         color=color, edgecolor="white", linewidth=0.5)
        axes[i].set_title(feat.replace("_", " ").title(), fontweight="bold")
        axes[i].set_xlabel("cm"); axes[i].spines[["top","right"]].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.suptitle("Feature Distributions by Species", fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_boxplots(df):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.flatten()
    for i, feat in enumerate(FEATURE_NAMES):
        groups = [df[df["species_name"] == s][feat].values for s in TARGET_NAMES]
        bp = axes[i].boxplot(groups, patch_artist=True, notch=True,
                             medianprops={"color": "white", "linewidth": 2})
        for patch, color in zip(bp["boxes"], PALETTE.values()):
            patch.set_facecolor(color); patch.set_alpha(0.8)
        axes[i].set_xticklabels(TARGET_NAMES, fontsize=9)
        axes[i].set_title(feat.replace("_", " ").title(), fontweight="bold")
        axes[i].spines[["top","right"]].set_visible(False)
    fig.suptitle("Feature Boxplots by Species", fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_heatmap(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = df[FEATURE_NAMES].corr()
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="RdYlGn",
                vmin=-1, vmax=1, linewidths=0.5, linecolor="white",
                square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_class_dist(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["species_name"].value_counts()
    bars = ax.bar(counts.index, counts.values,
                  color=[PALETTE[s] for s in counts.index],
                  width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5,
                str(val), ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, counts.max() + 10)
    ax.set_title("Class Distribution", fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_model_comparison():
    if not os.path.exists("screenshots/model_comparison.png"):
        return None
    return "screenshots/model_comparison.png"


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🌸 Iris Classifier")
        st.markdown("---")
        page = st.selectbox(
            "📌 Navigate to",
            ["🔮 Predict Species", "📊 Dataset Overview",
             "📈 EDA Visualizations", "🏆 Model Performance", "ℹ️ About Project"],
        )
        st.markdown("---")
        st.markdown("### 🎛️ Flower Measurements")
        sl = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1, 0.1)
        sw = st.slider("Sepal Width  (cm)", 2.0, 4.5, 3.5, 0.1)
        pl = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4, 0.1)
        pw = st.slider("Petal Width  (cm)", 0.1, 2.5, 0.2, 0.1)
        predict_clicked = st.button("🔮 Predict", use_container_width=True,
                                    type="primary")
        st.markdown("---")
        st.markdown(
            "<small>Built with ❤️ using Scikit-learn & Streamlit</small>",
            unsafe_allow_html=True,
        )
    return page, sl, sw, pl, pw, predict_clicked


# ─────────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────────

def page_predict(model, scaler, sl, sw, pl, pw, predict_clicked):
    # Hero
    st.markdown("""
    <div class="hero">
        <h1>🌸 Iris Flower Classification</h1>
        <p>Machine Learning-powered species prediction using Support Vector Machine</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="section-title">📐 Input Measurements</div>',
                    unsafe_allow_html=True)
        mc1, mc2 = st.columns(2)
        mc1.metric("Sepal Length", f"{sl} cm")
        mc2.metric("Sepal Width",  f"{sw} cm")
        mc1.metric("Petal Length", f"{pl} cm")
        mc2.metric("Petal Width",  f"{pw} cm")

        # Always show live prediction
        result = make_prediction(model, scaler, sl, sw, pl, pw)
        species = result["species"]
        conf = result["confidence"]

        css_class = f"pred-{species.lower()}"
        info = SPECIES_INFO[species]

        st.markdown(f"""
        <div class="pred-box {css_class}">
            <div style="font-size:1rem;color:#555;">Predicted Species</div>
            <div class="pred-species">{info['emoji']} Iris {species}</div>
            <div class="pred-conf">Confidence: <strong>{conf*100:.1f}%</strong></div>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-title">📊 Class Probabilities</div>',
                    unsafe_allow_html=True)
        result2 = make_prediction(model, scaler, sl, sw, pl, pw)
        for sp, prob in result2["probabilities"].items():
            col_a, col_b = st.columns([3, 1])
            col_a.progress(prob, text=f"{SPECIES_INFO[sp]['emoji']} {sp}")
            col_b.write(f"**{prob*100:.1f}%**")

        st.markdown('<div class="section-title">🌿 Species Info</div>',
                    unsafe_allow_html=True)
        info = SPECIES_INFO[species]
        st.info(f"**{info['emoji']} Iris {species}**\n\n{info['desc']}\n\n"
                f"🌍 *{info['habitat']}*")


def page_dataset(df):
    st.markdown("""
    <div class="hero">
        <h1>📊 Dataset Overview</h1>
        <p>Iris dataset from Scikit-learn — 150 samples, 4 features, 3 classes</p>
    </div>""", unsafe_allow_html=True)

    # Stats row
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown('<div class="metric-card card-green"><div class="metric-value">150</div><div class="metric-label">Total Samples</div></div>', unsafe_allow_html=True)
    c2.markdown('<div class="metric-card card-blue"><div class="metric-value">4</div><div class="metric-label">Features</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="metric-card card-orange"><div class="metric-value">3</div><div class="metric-label">Classes</div></div>', unsafe_allow_html=True)
    c4.markdown('<div class="metric-card card-pink"><div class="metric-value">0</div><div class="metric-label">Missing Values</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🔍 Sample Records</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10).style.background_gradient(cmap="Blues", subset=FEATURE_NAMES),
                 use_container_width=True)

    st.markdown('<div class="section-title">📋 Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df[FEATURE_NAMES].describe().round(3).style.background_gradient(cmap="Greens"),
                 use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">🏷️ Class Distribution</div>', unsafe_allow_html=True)
        st.pyplot(plot_class_dist(df))
    with col2:
        st.markdown('<div class="section-title">🔥 Correlation Heatmap</div>', unsafe_allow_html=True)
        st.pyplot(plot_heatmap(df))


def page_eda(df):
    st.markdown("""
    <div class="hero">
        <h1>📈 Exploratory Data Analysis</h1>
        <p>Visual insights into the Iris dataset feature distributions and relationships</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">🔗 Pairplot — Feature Relationships</div>', unsafe_allow_html=True)
    with st.spinner("Rendering pairplot…"):
        st.pyplot(plot_pairplot(df))

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">📊 Feature Histograms</div>', unsafe_allow_html=True)
        st.pyplot(plot_histograms(df))
    with col2:
        st.markdown('<div class="section-title">📦 Boxplots</div>', unsafe_allow_html=True)
        st.pyplot(plot_boxplots(df))


def page_model():
    st.markdown("""
    <div class="hero">
        <h1>🏆 Model Performance</h1>
        <p>Comparison of 6 machine learning algorithms trained on the Iris dataset</p>
    </div>""", unsafe_allow_html=True)

    # Results table
    results = {
        "Model": ["Support Vector Machine", "Logistic Regression",
                  "K-Nearest Neighbors", "Decision Tree",
                  "Random Forest", "Naive Bayes"],
        "Accuracy": [0.9667, 0.9333, 0.9333, 0.9333, 0.9333, 0.9333],
        "Precision": [0.9697, 0.9333, 0.9444, 0.9333, 0.9333, 0.9333],
        "Recall": [0.9667, 0.9333, 0.9333, 0.9333, 0.9333, 0.9333],
        "F1 Score": [0.9666, 0.9333, 0.9327, 0.9333, 0.9333, 0.9333],
        "CV Mean": [0.9667, 0.9583, 0.9417, 0.9500, 0.9500, 0.9496],
    }
    df_res = pd.DataFrame(results)

    st.markdown('<div class="section-title">📋 Performance Comparison Table</div>', unsafe_allow_html=True)

    def highlight_best(s):
        is_max = s == s.max()
        return ["background-color: #e8f5e9; font-weight: bold" if v else "" for v in is_max]

    num_cols = ["Accuracy", "Precision", "Recall", "F1 Score", "CV Mean"]
    styled = df_res.style.apply(highlight_best, subset=num_cols).format(
        {c: "{:.4f}" for c in num_cols}
    )
    st.dataframe(styled, use_container_width=True)

    st.markdown('<div class="section-title">🏅 Best Model</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown('<div class="metric-card card-green"><div class="metric-value">SVM</div><div class="metric-label">Best Algorithm</div></div>', unsafe_allow_html=True)
    c2.markdown('<div class="metric-card card-blue"><div class="metric-value">96.67%</div><div class="metric-label">Test Accuracy</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="metric-card card-orange"><div class="metric-value">0.9697</div><div class="metric-label">Precision</div></div>', unsafe_allow_html=True)
    c4.markdown('<div class="metric-card card-pink"><div class="metric-value">0.9666</div><div class="metric-label">F1 Score</div></div>', unsafe_allow_html=True)

    if os.path.exists("screenshots/model_comparison.png"):
        st.markdown('<div class="section-title">📊 Visual Comparison</div>', unsafe_allow_html=True)
        st.image("screenshots/model_comparison.png", use_column_width=True)

    if os.path.exists("screenshots/confusion_matrices.png"):
        st.markdown('<div class="section-title">🔢 Confusion Matrices</div>', unsafe_allow_html=True)
        st.image("screenshots/confusion_matrices.png", use_column_width=True)


def page_about():
    st.markdown("""
    <div class="hero">
        <h1>ℹ️ About This Project</h1>
        <p>End-to-end Machine Learning portfolio project — Iris Flower Classification</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🎯 Project Overview")
        st.markdown("""
        This project demonstrates a **complete Machine Learning pipeline** from raw data
        to a deployed web application. It classifies Iris flowers into three species
        — *Setosa*, *Versicolor*, and *Virginica* — using four petal/sepal measurements.

        **Tech Stack:**
        - 🐍 Python 3.11
        - 🤖 Scikit-learn (ML models)
        - 🎨 Streamlit (Web UI)
        - 📊 Matplotlib / Seaborn (Visualizations)
        - 🗄️ Pandas / NumPy (Data processing)
        """)

        st.markdown("### 🔬 Dataset")
        st.markdown("""
        | Property | Value |
        |---|---|
        | Source | UCI Machine Learning Repository |
        | Samples | 150 (50 per class) |
        | Features | 4 (sepal & petal dimensions) |
        | Classes | 3 (Setosa, Versicolor, Virginica) |
        | Missing Values | None |
        """)

    with col2:
        st.markdown("### ⚙️ Pipeline Steps")
        steps = [
            ("1️⃣", "Data Collection", "Load Iris dataset; export to CSV"),
            ("2️⃣", "EDA", "Pairplot, histograms, boxplots, heatmap"),
            ("3️⃣", "Preprocessing", "Stratified split 80:20 + StandardScaler"),
            ("4️⃣", "Model Training", "6 algorithms benchmarked"),
            ("5️⃣", "Evaluation", "Accuracy, Precision, Recall, F1, CM"),
            ("6️⃣", "Model Selection", "SVM selected — 96.67% accuracy"),
            ("7️⃣", "Deployment", "Streamlit Community Cloud"),
        ]
        for icon, title, desc in steps:
            st.markdown(f"**{icon} {title}** — {desc}")

        st.markdown("### 🚀 Deployment")
        st.markdown("""
        ```bash
        # 1. Clone repository
        git clone https://github.com/<your-username>/iris-classifier.git
        cd iris-classifier

        # 2. Install dependencies
        pip install -r requirements.txt

        # 3. Train model
        python train_model.py

        # 4. Launch app
        streamlit run app.py
        ```
        Deploy free on **Streamlit Community Cloud** at streamlit.io/cloud
        """)

    st.markdown("### 🌱 Future Improvements")
    cols = st.columns(3)
    improvements = [
        ("🔄", "Hyperparameter Tuning", "Grid / Random search for all models"),
        ("🖼️", "Image Classification", "CNN to classify from flower photos"),
        ("📱", "REST API", "FastAPI backend for programmatic access"),
        ("🌐", "Multi-dataset", "Extend to more flower species"),
        ("📈", "AutoML", "Integrate TPOT / auto-sklearn"),
        ("🔔", "Explainability", "SHAP / LIME for prediction explanations"),
    ]
    for i, (icon, title, desc) in enumerate(improvements):
        cols[i % 3].markdown(f"**{icon} {title}**\n\n{desc}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    model, scaler = load_model_and_scaler()
    df = load_dataset()

    page, sl, sw, pl, pw, predict_clicked = render_sidebar()

    if page == "🔮 Predict Species":
        page_predict(model, scaler, sl, sw, pl, pw, predict_clicked)
    elif page == "📊 Dataset Overview":
        page_dataset(df)
    elif page == "📈 EDA Visualizations":
        page_eda(df)
    elif page == "🏆 Model Performance":
        page_model()
    elif page == "ℹ️ About Project":
        page_about()


if __name__ == "__main__":
    main()
