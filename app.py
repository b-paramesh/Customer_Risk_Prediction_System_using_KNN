import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="Customer Risk Prediction System (KNN)", page_icon="📊", layout="centered")

st.title("Customer Risk Prediction System (KNN)")
st.write("This system predicts customer risk by comparing them with similar customers.")
st.markdown("---")

@st.cache_data
def load_data():
    df = pd.read_csv("credit_risk_dataset.csv")
    df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].median())
    df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())
    return df

df = load_data()

X = df[['person_age', 'person_income', 'loan_amnt', 'cb_person_cred_hist_length']]
y = df['loan_status']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

st.sidebar.header("Customer Details")

age = st.sidebar.slider("Age", 18, 70, 30)
income = st.sidebar.number_input("Annual Income", min_value=5000, max_value=500000, value=50000, step=1000)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=1000, max_value=500000, value=20000, step=1000)
credit_history = st.sidebar.selectbox("Credit History", ["Yes", "No"])
k_value = st.sidebar.slider("K Value (Number of Neighbors)", 1, 15, 5)

credit_history_val = 5 if credit_history == "Yes" else 1

model = KNeighborsClassifier(n_neighbors=k_value)
model.fit(X_train, y_train)

if st.button("Predict Customer Risk"):
    input_data = np.array([[age, income, loan_amount, credit_history_val]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    neighbors = model.kneighbors(input_scaled, return_distance=False)[0]
    neighbor_labels = y_train.iloc[neighbors]

    high_risk = sum(neighbor_labels)
    low_risk = len(neighbor_labels) - high_risk

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.markdown("<h2 style='color:red;text-align:center;'>🔴 High Risk Customer</h2>", unsafe_allow_html=True)
    else:
        st.markdown("<h2 style='color:green;text-align:center;'>🟢 Low Risk Customer</h2>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Nearest Neighbors Explanation")
    st.write(f"Number of neighbors considered: {k_value}")
    st.write(f"High Risk neighbors: {high_risk}")
    st.write(f"Low Risk neighbors: {low_risk}")

    neighbor_df = df.iloc[neighbors][
        ['person_age', 'person_income', 'loan_amnt', 'cb_person_cred_hist_length', 'loan_status']
    ]
    st.dataframe(neighbor_df)

    st.markdown("---")
    st.subheader("Business Insight")
    st.info("This decision is based on similarity with nearby customers in feature space.")
