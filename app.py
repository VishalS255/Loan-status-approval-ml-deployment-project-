# Load the necessary libraries
import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Provide tab title to the web page
st.set_page_config('Diabetes Prediction Project',layout='wide')

# Provide title to the webpage
st.title('Diabetes Prediction Project')
st.subheader('By Sindhura Kuntamukkula')
st.subheader('Provide your test results below. Click on the Predict button to predict whether you have Diabetes or not')

# Take the user inputs for different categories
gender = st.selectbox('Gender: Select 0-Female, 1-Male',options=[0,1])
age = st.number_input('Enter your age: ',min_value=25,max_value=80)
urea = st.number_input('Enter Urea score: ',min_value=1.0,max_value=30.0)
cr = st.number_input('Enter Creatinine levels: ',min_value=5,max_value=1000)
HbA1c = st.number_input('Enter HbA1c levels: ',min_value=0.75,max_value=15.0)
Chol = st.number_input('Enter Chol levels: ',min_value=0,max_value=10)
TG   = st.number_input('Enter TG levels: ',min_value=0,max_value=10)
HDL  = st.number_input('Enter HDL levels: ',min_value=0,max_value=10)
LDL  = st.number_input('Enter LDL levels: ',min_value=0,max_value=10)
VLDL  = st.number_input('Enter VLDL levels: ',min_value=0,max_value=50)
BMI   = st.number_input('Enter BMI levels: ',min_value=15,max_value=50)

# Provide a button to user that provides Diabetes results
submit = st.button('Predict the Results')

# Load the picke files
with open('pre.pkl','rb') as file:
    pre=pickle.load(file)
with open('model.pkl','rb') as file:
    model = pickle.load(file)

# Predict the results
if submit:
    # Convert the above results into dictionary
    dct = {
        'Gender':[gender],
        'AGE':[age],
        'Urea':[urea],
        'Cr':[cr],
        'HbA1c':[HbA1c],
        'Chol':[Chol],
        'TG':[TG], 
        'HDL':[HDL], 
        'LDL':[LDL],
       'VLDL':[VLDL], 
       'BMI':[BMI]
    }
    # convert the dictionary into dataframe
    xnew = pd.DataFrame(dct)

    # transform the xnew content before predicting results
    xnew_pre = pre.transform(xnew)

    # predict the results
    res = model.predict(xnew_pre)
    res_proba = model.predict_proba(xnew_pre)
    max_prob = np.max(res_proba)
    if res[0]==0:
        res_op ='Non-Diabetic'
    elif res[0]==1:
        res_op = 'Diabetic'
    else:
        res_op='Predict_Diabetic'

    # Display the results
    st.subheader('Your results are: ')
    st.subheader(res_op)
    st.subheader(f'Probability is :{max_prob*100:.2f}%')
    st.progress(max_prob)
