import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Customer Risk Prediction System (KNN)",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Customer Risk Prediction System")
st.caption("Machine Learning powered risk assessment using K-Nearest Neighbors")
st.markdown("---")

# --------------------------------------------------
# Load & Preprocess Data
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("credit_risk_dataset.csv")

    # Handle missing values
    df["person_emp_length"].fillna(df["person_emp_length"].median(), inplace=True)
    df["loan_int_rate"].fillna(df["loan_int_rate"].median(), inplace=True)

    return df


df = load_data()

# Feature selection
FEATURES = [
    "person_age",
    "person_income",
    "loan_amnt",
    "cb_person_cred_hist_length"
]

TARGET = "loan_status"

X = df[FEATURES]
y = df[TARGET]

# --------------------------------------------------
# Train-Test Split & Scaling
# --------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# Sidebar Inputs
# --------------------------------------------------
st.sidebar.header("🧑 Customer Information")

age = st.sidebar.slider("Age", 18, 70, 30)
income = st.sidebar.number_input(
    "Annual Income (₹)",
    min_value=5000,
    max_value=500000,
    value=50000,
    step=1000
)
loan_amount = st.sidebar.number_input(
    "Loan Amount (₹)",
    min_value=1000,
    max_value=500000,
    value=20000,
    step=1000
)

credit_history = st.sidebar.selectbox(
    "Credit History Length",
    ["Short", "Long"]
)

k_value = st.sidebar.slider(
    "K Value (No. of Neighbors)",
    min_value=1,
    max_value=15,
    value=5,
    step=2
)

# Encode credit history
credit_history_val = 5 if credit_history == "Long" else 1

# --------------------------------------------------
# Model Training
# --------------------------------------------------
model = KNeighborsClassifier(
    n_neighbors=k_value,
    metric="minkowski",
    weights="distance"
)
model.fit(X_train, y_train)

# Model Accuracy
test_accuracy = accuracy_score(y_test, model.predict(X_test))

# --------------------------------------------------
# Prediction Section
# --------------------------------------------------
st.markdown("### 🔍 Risk Prediction")

if st.button("Predict Customer Risk", use_container_width=True):
    input_data = np.array([[
        age,
        income,
        loan_amount,
        credit_history_val
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    neighbors_idx = model.kneighbors(input_scaled, return_distance=False)[0]
    neighbor_labels = y_train.iloc[neighbors_idx]

    high_risk_count = neighbor_labels.sum()
    low_risk_count = len(neighbor_labels) - high_risk_count

    # --------------------------------------------------
    # Prediction Result
    # --------------------------------------------------
    st.markdown("---")
    st.subheader("📌 Prediction Result")

    if prediction == 1:
        st.error("🔴 **High Risk Customer**")
    else:
        st.success("🟢 **Low Risk Customer**")

    st.write(
        f"**Confidence:** "
        f"{max(probabilities) * 100:.2f}%"
    )

    # --------------------------------------------------
    # Nearest Neighbors Explanation
    # --------------------------------------------------
    st.markdown("---")
    st.subheader("📍 Nearest Neighbors Analysis")

    col1, col2, col3 = st.columns(3)
    col1.metric("K Neighbors", k_value)
    col2.metric("High Risk", high_risk_count)
    col3.metric("Low Risk", low_risk_count)

    neighbor_df = df.iloc[neighbors_idx][
        FEATURES + [TARGET]
    ]
    st.dataframe(neighbor_df, use_container_width=True)

    # --------------------------------------------------
    # Business Insight
    # --------------------------------------------------
    st.markdown("---")
    st.subheader("💡 Business Insight")

    st.info(
        "The prediction is made by comparing the customer with similar past customers "
        "based on age, income, loan amount, and credit history. "
        "A higher number of high-risk neighbors increases the probability of default."
    )

# --------------------------------------------------
# Model Performance
# --------------------------------------------------
st.markdown("---")
st.subheader("📈 Model Performance")
st.write(f"**Test Accuracy:** {test_accuracy * 100:.2f}%")

st.caption(
    "⚠️ This model is for educational purposes and should not be used as a sole decision-making tool."
)
