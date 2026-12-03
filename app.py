
import re
from io import BytesIO

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a customer is likely to leave using "
    "the Random Forest model from the Colab notebook."
)


FEATURES = [
    "age",
    "tenure_months",
    "contract",
    "monthly_charges",
    "support_calls",
    "internet_type_cable",
    "internet_type_dsl",
    "internet_type_fiber",
]


def clean_dataset(raw):

    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip()

    required = [
        "age",
        "tenure_months",
        "contract",
        "internet_type",
        "monthly_charges",
        "support_calls",
        "churn"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(missing)
        )

    df = df.drop_duplicates().copy()

    # Clean monthly charges
    df["monthly_charges"] = (
        df["monthly_charges"]
        .astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["monthly_charges"] = pd.to_numeric(
        df["monthly_charges"], errors="coerce"
    )

    # Clean numeric columns
    for col in ["age", "tenure_months", "support_calls"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["age"] > 100, "age"] = None

    for col in ["age", "tenure_months", "monthly_charges", "support_calls"]:
        if df[col].notna().any():
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(0)

    # Contract encoding
    df["contract"] = (
        df["contract"].astype(str).str.strip().str.lower()
    )

    df["contract"] = df["contract"].replace({
        "month to month": "month-to-month",
        "one year": "one-year",
        "two year": "two-year",
    })

    df["contract"] = df["contract"].map({
        "month-to-month": 0,
        "one-year": 1,
        "two-year": 2,
    })

    # Internet type cleaning
    df["internet_type"] = (
        df["internet_type"].astype(str).str.strip().str.lower()
    )

    df["internet_type"] = df["internet_type"].replace({
        "fibre": "fiber"
    })

    # One-hot encoding
    df = pd.get_dummies(
        df,
        columns=["internet_type"],
        dtype=int
    )

    for col in [
        "internet_type_cable",
        "internet_type_dsl",
        "internet_type_fiber"
    ]:
        if col not in df.columns:
            df[col] = 0

    # Clean churn target
    df["churn"] = (
        df["churn"].astype(str).str.strip().str.capitalize()
    )

    df = df[df["churn"].isin(["Yes", "No"])].copy()

    X = df[FEATURES].copy()
    y = df["churn"].copy()

    for col in FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

        if X[col].isna().any():
            if X[col].notna().any():
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(0)

    X = X.fillna(0)

    if len(y) == 0 or y.nunique() < 2:
        raise ValueError(
            "Churn column must contain both Yes and No values."
        )

    return df, X, y


# Cache the trained model and dataset
@st.cache_resource
def fit_model(csv_bytes):

    raw = pd.read_csv(BytesIO(csv_bytes))

    cleaned, X, y = clean_dataset(raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        oob_score=True,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    test_accuracy = accuracy_score(
        y_test, test_predictions
    )

    # Train final model on complete dataset
    final_model = RandomForestClassifier(
        n_estimators=100,
        oob_score=True,
        random_state=42
    )

    final_model.fit(X, y)

    return (
        cleaned,
        X,
        y,
        model,
        final_model,
        y_test,
        test_predictions,
        train_accuracy,
        test_accuracy
    )


# Sidebar dataset upload
st.sidebar.header("Dataset")

uploaded = st.sidebar.file_uploader(
    "Upload customer_churn.csv",
    type=["csv"]
)

if uploaded is not None:
    csv_bytes = uploaded.getvalue()

else:
    try:
        with open("customer_churn.csv", "rb") as f:
            csv_bytes = f.read()

        st.sidebar.success(
            "Using customer_churn.csv from GitHub repository."
        )

    except FileNotFoundError:
        st.warning(
            "Please upload customer_churn.csv using the sidebar "
            "or add it beside app.py in your GitHub repository."
        )
        st.stop()


# Train model
try:
    (
        cleaned,
        X,
        y,
        evaluation_model,
        model,
        y_test,
        y_pred,
        train_acc,
        test_acc
    ) = fit_model(csv_bytes)

except Exception as error:
    st.error(
        f"Could not load data or train the model: {error}"
    )
    st.stop()


# Dataset overview
st.subheader("Dataset Overview")

a, b, c, d = st.columns(4)

a.metric("Rows after duplicate removal", f"{len(cleaned):,}")
b.metric("Training features", len(FEATURES))
c.metric("Train accuracy", f"{train_acc:.3f}")
d.metric("Test accuracy", f"{test_acc:.3f}")


# Charts and dataset preview
left, right = st.columns(2)

with left:
    st.write("**Churn Distribution**")

    st.bar_chart(
        y.value_counts().rename_axis("Churn").to_frame("Customers")
    )

with right:
    st.write("**Cleaned Dataset Preview**")

    st.dataframe(
        cleaned[
            [
                "age",
                "tenure_months",
                "contract",
                "monthly_charges",
                "support_calls",
                "churn"
            ]
        ].head(10),
        width="stretch"
    )


st.divider()


# Prediction form
st.subheader("Predict Churn for a New Customer")

st.caption(
    "Enter customer details to predict whether the customer "
    "is likely to leave."
)

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=28,
            step=1
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=120,
            value=3,
            step=1
        )

    with col2:
        contract_label = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        monthly = st.number_input(
            "Monthly charges (₹)",
            min_value=0,
            value=1200,
            step=10
        )

    with col3:
        internet_label = st.selectbox(
            "Internet type",
            ["Cable", "DSL", "Fiber"]
        )

        support = st.number_input(
            "Support calls",
            min_value=0,
            max_value=100,
            value=4,
            step=1
        )

    submitted = st.form_submit_button(
        "Predict Churn",
        type="primary"
    )


if submitted:

    contract_code = {
        "Month-to-month": 0,
        "One year": 1,
        "Two year": 2
    }[contract_label]

    customer = pd.DataFrame(
        [{
            "age": age,
            "tenure_months": tenure,
            "contract": contract_code,
            "monthly_charges": monthly,
            "support_calls": support,
            "internet_type_cable": int(internet_label == "Cable"),
            "internet_type_dsl": int(internet_label == "DSL"),
            "internet_type_fiber": int(internet_label == "Fiber"),
        }],
        columns=FEATURES
    )

    prediction = model.predict(customer)[0]

    probabilities = model.predict_proba(customer)[0]

    probability_by_class = dict(
        zip(model.classes_, probabilities)
    )

    if prediction == "Yes":
        st.warning(
            "Prediction: This customer is likely to leave "
            "(Churn = Yes)."
        )
    else:
        st.success(
            "Prediction: This customer is likely to stay "
            "(Churn = No)."
        )

    p1, p2 = st.columns(2)

    p1.metric(
        "Probability of staying (No)",
        f"{probability_by_class.get('No', 0):.1%}"
    )

    p2.metric(
        "Probability of leaving (Yes)",
        f"{probability_by_class.get('Yes', 0):.1%}"
    )

    st.caption(
        "Probabilities are model estimates, not guarantees."
    )


# Model evaluation
with st.expander("Model Evaluation and Feature Importance"):

    st.write(
        "**Model:** RandomForestClassifier("
        "n_estimators=100, oob_score=True, random_state=42)"
    )

    st.write(
        f"**Out-of-bag score:** {model.oob_score_:.3f}"
    )

    st.write(
        "**Confusion Matrix "
        "(rows = actual, columns = predicted):**"
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=evaluation_model.classes_
    )

    st.dataframe(
        pd.DataFrame(
            cm,
            index=evaluation_model.classes_,
            columns=evaluation_model.classes_
        ),
        width="stretch"
    )

    st.write("**Classification Report:**")

    st.code(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    importance = pd.Series(
        model.feature_importances_,
        index=FEATURES
    ).sort_values(ascending=False)

    st.write("**Feature Importance:**")

    st.bar_chart(importance)


st.caption(
    "This app follows the cleaning, encoding, train/test split, "
    "and Random Forest settings from the Colab notebook."
)
