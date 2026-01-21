import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pickle

model = tf.keras.models.load_model('model.h5')

with open('labelencoder_gender.pkl','rb') as file:
    gender_encoded = pickle.load(file)

with open('geographyOHE.pkl','rb') as file:
    geo_encoded = pickle.load(file)

with open('scaled.pkl','rb') as file:
    scaled_data = pickle.load(file)


#code for streamlit app
st.title('Customer Churn Prediction')    
geography = st.selectbox('Geography', geo_encoded.categories_[0])
gender = st.selectbox('Gender', gender_encoded.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [gender_encoded.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

geo = geo_encoded.transform([[geography]]).toarray()
geo_coded = pd.DataFrame(geo,columns=geo_encoded.get_feature_names_out(['Geography']))

input_data = pd.concat([input_data,geo_coded],axis=1)
input_data_scaled = scaled_data.transform(input_data)
prediction = model.predict(input_data_scaled)

st.write("Churn Probablity:", prediction[0][0])
if prediction>0.5:
    st.write("Customer will be churned")
else:
    st.write("Customer wont be churned")