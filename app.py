import streamlit as st
import pandas as pd
import pickle

# Load final model
with open("my_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load dataset only to recreate the same dummy-variable columns
df = pd.read_csv("loan_data_analysis_final.csv")

# Match notebook 
df = df.drop(columns=["User ID", "applications"])
df["FICO_score"] = df["FICO_score"].fillna(df["FICO_score"].median())
df["Monthly_Gross_Income"] = df["Monthly_Gross_Income"].fillna(df["Monthly_Gross_Income"].median())
df["Employment_Sector"] = df["Employment_Sector"].fillna("Unknown")

X = df.drop(columns=["Approved", "bounty"])
X_encoded = pd.get_dummies(X, drop_first=True)
model_columns = X_encoded.columns

st.title("Loan Approval Predictor")
st.write("Enter applicant information to predict whether the loan will be approved.")

# User inputs
reason = st.selectbox("Loan Reason", df["Reason"].unique())
requested_amount = st.number_input("Requested Loan Amount", min_value=0, value=50000)
granted_amount = st.number_input("Granted Loan Amount", min_value=0, value=50000)
fico_score = st.number_input("FICO Score", min_value=300, max_value=850, value=650)
fico_group = st.selectbox("FICO Score Group", df["Fico_Score_group"].unique())
employment_status = st.selectbox("Employment Status", df["Employment_Status"].unique())
employment_sector = st.selectbox("Employment Sector", df["Employment_Sector"].unique())
monthly_income = st.number_input("Monthly Gross Income", value=5000)
housing_payment = st.number_input("Monthly Housing Payment", min_value=0, value=1500)
bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", [0, 1])
lender = st.selectbox("Lender", ["A", "B", "C"])

# Create input row
input_data = pd.DataFrame({
    "Reason": [reason],
    "Granted_Loan_Amount": [granted_amount],
    "Requested_Loan_Amount": [requested_amount],
    "FICO_score": [fico_score],
    "Fico_Score_group": [fico_group],
    "Employment_Status": [employment_status],
    "Employment_Sector": [employment_sector],
    "Monthly_Gross_Income": [monthly_income],
    "Monthly_Housing_Payment": [housing_payment],
    "Ever_Bankrupt_or_Foreclose": [bankrupt],
    "Lender": [lender]
})

# Encode input and align columns
input_encoded = pd.get_dummies(input_data, drop_first=True)
input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

if st.button("Predict Approval"):
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    st.write(f"Approval Probability: {probability:.2%}")

    if prediction == 1:
        st.success("Prediction: Approved")
    else:
        st.error("Prediction: Not Approved")


    # Compare lenders feature
    payouts = {"A": 250, "B": 350, "C": 150}

    results = []

    for lender_option in ["A", "B", "C"]:
        input_data_lender = input_data.copy()
        input_data_lender["Lender"] = lender_option

        encoded_lender = pd.get_dummies(input_data_lender, drop_first=True)
        encoded_lender = encoded_lender.reindex(columns=model_columns, fill_value=0)

        prob = model.predict_proba(encoded_lender)[0][1]
        expected_value = prob * payouts[lender_option]

        results.append({
            "Lender": lender_option,
            "Approval Probability": prob,
            "Payout": payouts[lender_option],
            "Expected Value": expected_value
        })

    results_df = pd.DataFrame(results)

    st.subheader("Lender Recommendation")
    st.dataframe(results_df)

    best_lender = results_df.sort_values("Expected Value", ascending=False).iloc[0]
    st.success(
        f"Recommended Lender: {best_lender['Lender']} "
        f"with expected value ${best_lender['Expected Value']:.2f}"
    )
    
    