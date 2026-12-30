from pathlib import Path

import streamlit as st
import joblib
import pandas as pd

# set the tab title
st.set_page_config("Deployment Project")

# Load the custom styling. Streamlit does not pick up static/style.css by itself
css = (Path(__file__).parent / "static" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# Set the page title
st.title("Loan Status Prediction Project")

# Set header
st.subheader("By Vishal Surwase")

# Load the pipeline (data cleaning, preprocessing) and model
# cache_resource loads them once instead of on every interaction
@st.cache_resource
def load_artifacts():
    pre = joblib.load("EnsemblePipeline.joblib")
    model = joblib.load("Ensemble_XG_BoostModel.joblib")
    return pre, model

pre, model = load_artifacts()

# Create Input boxes that takes input from the user
# Allowed ranges, based on the training data. They are checked below instead of with
# min_value/max_value, because Streamlit then silently keeps the last valid value
LIMITS = {
    "Age (years)": (20, 100),
    "Annual Income": (9600, 1824000),
    "Employment Length (years)": (0, 60),
    "Loan Amount": (500, 35000),
    "Interest Rate (%)": (5.0, 24.0),
    "Credit History (years)": (2, 30),
}

def number_box(label, value, step):
    low, high = LIMITS[label]
    return st.number_input(f"{label}: {low:,} to {high:,}", value=value, step=step)

Age = number_box("Age (years)", value=26, step=1)
Income = number_box("Annual Income", value=58000, step=1000)
Home_Ownership = st.selectbox("Home Ownership",options=['RENT', 'OWN', 'MORTGAGE', 'OTHER'])
Employee_length = number_box("Employment Length (years)", value=4, step=1)
Loan_Intent = st.selectbox("Loan Intent",options=['EDUCATION','MEDICAL','PERSONAL','VENTURE','DEBTCONSOLIDATION','HOMEIMPROVEMENT'])
Loan_Grade = st.selectbox("Loan Grade",options=['B', 'C', 'A', 'D', 'E', 'F', 'G'])
Loan_Amount = number_box("Loan Amount", value=8000, step=500)
Interest_Rate = number_box("Interest Rate (%)", value=10.75, step=0.25)
Default_on_file = st.selectbox("Default On File",options=['N', 'Y'])
Credit_History = number_box("Credit History (years)", value=4, step=1)

# Check every number against its allowed range
entered = {
    "Age (years)": Age,
    "Annual Income": Income,
    "Employment Length (years)": Employee_length,
    "Loan Amount": Loan_Amount,
    "Interest Rate (%)": Interest_Rate,
    "Credit History (years)": Credit_History,
}
errors = []
for label, value in entered.items():
    low, high = LIMITS[label]
    if value is None or not low <= value <= high:
        errors.append(f"{label} must be between {low:,} and {high:,}.")

if not errors:
    # Loan amount as a fraction of income (0.14 means 14%), calculated so the user cannot enter it wrongly
    Percent_Income = round(Loan_Amount / Income, 2)
    st.write(f"Loan amount is {Percent_Income:.0%} of annual income")
    if Percent_Income > 0.83:
        st.warning("This loan is larger, relative to income, than any in the training data, so the prediction may be unreliable.")

# Include a button. After providing all the inputs, user will click on the button. The button should provide the necessary predictions
submit = st.button("Predict Loan Status")

if submit and errors:
    st.error("Please enter the values correctly:\n\n" + "\n".join(f"- {e}" for e in errors))
elif submit:
    data = {
        'person_age':[Age],
        'person_income':[Income],
        'person_home_ownership':[Home_Ownership],
        'person_emp_length':[Employee_length],
        'loan_intent':[Loan_Intent],
        'loan_grade':[Loan_Grade],
        'loan_amnt':[Loan_Amount],
        'loan_int_rate':[Interest_Rate],
        'loan_percent_income':[Percent_Income],
        'cb_person_default_on_file':[Default_on_file],
        'cb_person_cred_hist_length':[Credit_History]
    }
    # Convert above dictionary into dataframe first
    xnew = pd.DataFrame(data)
    # Apply data cleaning and preprocessing on new data using pre pipeline
    xnew_pre = pre.transform(xnew)
    # predictions
    preds = model.predict(xnew_pre)
    # model classes: 1 = likely to default, 0 = likely to repay
    if preds[0]==0:
        op = 'Loan Status is Approved'
        # st.subheader('Loan Status is Approved')
    else:
        op = 'Loan Status is Not Approved'
        # st.subheader('Loan Status is Not Approved')
    
    st.subheader(op)
