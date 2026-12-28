import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             mean_absolute_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

FEATURES = ["studytime", "failures", "absences", "G1", "G2"]

st.set_page_config(page_title="Student Score Predictor", page_icon="🎓")


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    data = fetch_ucirepo(id=320)
    return pd.concat([data.data.features, data.data.targets], axis=1)


@st.cache_resource(show_spinner="Training models...")
def train(df):
    X = df[FEATURES]
    y_score = df["G3"]
    y_pass = (df["G3"] >= 10).astype(int)
    X_train, X_test, s_train, s_test, p_train, p_test = train_test_split(
        X, y_score, y_pass, test_size=0.2, random_state=42, stratify=y_pass)

    reg = LinearRegression().fit(X_train, s_train)
    clf = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, p_train)

    score_pred = reg.predict(X_test)
    pass_pred = clf.predict(X_test)
    pass_prob = clf.predict_proba(X_test)[:, 1]
    metrics = {
        "Baseline accuracy": p_test.mean(),
        "Accuracy": accuracy_score(p_test, pass_pred),
        "Precision": precision_score(p_test, pass_pred),
        "Recall": recall_score(p_test, pass_pred),
        "ROC AUC": roc_auc_score(p_test, pass_prob),
        "MAE (marks)": mean_absolute_error(s_test, score_pred),
        "R2 score": r2_score(s_test, score_pred),
    }
    return reg, clf, metrics, p_test, pass_pred, pass_prob


df = load_data()
reg, clf, metrics, p_test, pass_pred, pass_prob = train(df)

st.title("🎓 Student Score Predictor")
predict_tab, performance_tab, data_tab = st.tabs(["Predict", "Model Performance", "Dataset"])

with predict_tab:
    with st.form("student"):
        g1 = st.slider("First period grade (G1)", 0, 20, 12)
        g2 = st.slider("Second period grade (G2)", 0, 20, 12)
        studytime = st.selectbox(
            "Weekly study time", [1, 2, 3, 4], index=1,
            format_func=lambda v: {1: "Under 2 hours", 2: "2 to 5 hours",
                                   3: "5 to 10 hours", 4: "Over 10 hours"}[v])
        failures = st.number_input("Past class failures", 0, 3, 0)
        absences = st.number_input("Number of absences", 0, 93, 4)
        submitted = st.form_submit_button("Predict")

    if submitted:
        student = pd.DataFrame([[studytime, failures, absences, g1, g2]], columns=FEATURES)
        score = min(max(reg.predict(student)[0], 0), 20)
        chance = clf.predict_proba(student)[0, 1]
        left, right = st.columns(2)
        left.metric("Predicted final grade", f"{score:.1f} / 20")
        right.metric("Chance of passing", f"{chance:.0%}")
        if chance >= 0.5:
            st.success("Likely to pass")
        else:
            st.error("At risk of failing")

with performance_tab:
    st.caption("Measured on the 20% of students not used for training.")
    st.table(pd.DataFrame({"Value": [f"{v:.3f}" for v in metrics.values()]},
                          index=list(metrics)))

    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(p_test, pass_pred, display_labels=["Fail", "Pass"], ax=ax)
    st.pyplot(fig)

    st.subheader("ROC Curve")
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(p_test, pass_prob, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    st.pyplot(fig)

with data_tab:
    st.write(f"UCI Student Performance: {len(df)} students")
    st.dataframe(df)
