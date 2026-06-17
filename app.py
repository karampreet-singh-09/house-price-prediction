import streamlit as st
import pandas as pd
import joblib
import os

# Set page configuration
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

st.title("🏠 House Price Predictor")
st.write("Enter the details of the house below to get an estimated price.")

# Load the trained model
model_path = 'model/linear_regression_model.pkl'

@st.cache_resource
def load_model():
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        return None

model = load_model()

if model is None:
    st.error("Model not found! Please run `python train.py` first to train and save the model.")
else:
    # Create input fields in a form
    with st.form("prediction_form"):
        st.subheader("Property Details")
        
        # User inputs
        gr_liv_area = st.number_input("Square Footage (GrLivArea)", min_value=100, max_value=20000, value=1500, step=50)
        bedrooms = st.number_input("Number of Bedrooms", min_value=0, max_value=20, value=3, step=1)
        bathrooms = st.number_input("Number of Bathrooms (FullBath)", min_value=0, max_value=10, value=2, step=1)
        
        # Submit button
        submit_button = st.form_submit_button(label="Predict Price")
        
    if submit_button:
        # Prepare input data matching exactly the feature names used during training
        input_data = pd.DataFrame({
            'GrLivArea': [gr_liv_area],
            'BedroomAbvGr': [bedrooms],
            'FullBath': [bathrooms]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Display the result with a nice format
        st.success(f"### Estimated House Price: ${prediction:,.2f}")
        st.balloons()
