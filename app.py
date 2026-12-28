import streamlit as st
import joblib
import pandas as pd

# set the tab title
st.set_page_config("Deployment Project")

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
# Limits are based on the ranges in the training data
Age = st.number_input("Age (years)",min_value=20,max_value=100,value=26,step=1)
Income = st.number_input("Annual Income",min_value=9600,max_value=1824000,value=58000,step=1000)
Home_Ownership = st.selectbox("Home Ownership",options=['RENT', 'OWN', 'MORTGAGE', 'OTHER'])
Employee_length = st.number_input("Employment Length (years)",min_value=0,max_value=60,value=4,step=1)
Loan_Intent = st.selectbox("Loan Intent",options=['EDUCATION','MEDICAL','PERSONAL','VENTURE','DEBTCONSOLIDATION','HOMEIMPROVEMENT'])
Loan_Grade = st.selectbox("Loan Grade",options=['B', 'C', 'A', 'D', 'E', 'F', 'G'])
Loan_Amount = st.number_input("Loan Amount",min_value=500,max_value=35000,value=8000,step=500)
Interest_Rate = st.number_input("Interest Rate (%)",min_value=5.0,max_value=24.0,value=10.75,step=0.25)
Default_on_file = st.selectbox("Default On File",options=['N', 'Y'])
Credit_History = st.number_input("Credit History (years)",min_value=2,max_value=30,value=4,step=1)

# Loan amount as a fraction of income (0.14 means 14%), calculated so the user cannot enter it wrongly
Percent_Income = round(Loan_Amount / Income, 2)
st.write(f"Loan amount is {Percent_Income:.0%} of annual income")
if Percent_Income > 0.83:
    st.warning("This loan is larger, relative to income, than any in the training data, so the prediction may be unreliable.")

# Include a button. After providing all the inputs, user will click on the button. The button should provide the necessary predictions
submit = st.button("Predict Loan Status")

if submit:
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
