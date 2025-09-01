import streamlit as st
import pickle
import numpy as np

# Load the model
with open('Logistic_regression.pkl', 'rb') as f:
    model = pickle.load(f)

# App title
st.title("Iris Flower Species Prediction")
st.write("Enter the flower features below:")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

# Predict button
if st.button("Predict"):
    # Prepare the data
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Make prediction
    prediction = model.predict(input_data)

    st.success(f"Predicted Species: {prediction[0]}")
