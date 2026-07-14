import pandas as pd
import pickle as pkl
import streamlit as st
smoking_map = {
    'No Info': -1,
    'never': 0,
    'former': 1,
    'ever': 2,
    'not current': 3,
    'current': 4
}

def smoke_map(x):
    return x.replace(smoking_map)

df = pd.read_csv('data.csv')
pipe = pkl.load(open("CPP.pkl","rb+"))

st.title('🩺 Diabetes Risk Predictor')
st.write("Predict the likelihood of diabetes using a machine learning model trained on patient health indicators.")

col1, col2 = st.columns(2)
_, col, _ = st.columns([1,2,1])

with col1:
    genders = df['gender'].unique()
    gender = st.selectbox("Select gender : ",genders)

    hypertension = st.selectbox("Has hypertension : ",["Yes","No"])
    if hypertension == "Yes":
        hypertension=1
    else:
        hypertension=0

    smoking_historys = df['smoking_history'].unique()
    smoking_history = st.selectbox("Smoking history?",smoking_historys)

    hba_1c_level = st.number_input("HbA1c Level (%)")



with col2 : 
    age = st.number_input("Enter age : ",min_value=5)

    heart_disease = st.selectbox("Has heart disease : ",["Yes","No"])
    if heart_disease== "Yes":
        heart_disease=1
    else:
        heart_disease=0

    bmi = st.number_input("BMI (kg/m²)")

    blood_glucose = st.number_input("Blood Glucose Level (mg/dL)")

input_df = pd.DataFrame({
    'gender': [gender],
    'age': [age],
    'hypertension': [hypertension],
    'heart_disease': [heart_disease],
    'smoking_history': [smoking_history],
    'bmi': [bmi],
    'HbA1c_level': [hba_1c_level],
    'blood_glucose_level': [blood_glucose]
})


if st.button("Predict Diabetes Risk",use_container_width=True):
    prediction = pipe.predict(input_df)
    if prediction[0] == 1:
        st.error("⚠️ High Risk of Diabetes")
        st.error("Please consult a healthcare professional for proper medical evaluation.")
    else:
        st.success("✅ Low Risk of Diabetes")
        st.success("Maintain a healthy lifestyle and continue regular checkups")

st.sidebar.title("ℹ️Model Information")
st.sidebar.write("Algorithm : Logistic Regression")
st.sidebar.write("Test Accuracy : 96.011%")
st.sidebar.write("Features used : ")
st.sidebar.markdown("""
- Gender
- Age
- Hypertension
- Heart Disease
- Smoking History
- BMI
- HbA1c Level
- Blood Glucose Level
""")

st.sidebar.info(
    "This prediction is generated using a machine learning model "
    "and should not replace professional medical advice."
)