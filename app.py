import streamlit as st
import numpy as np
import joblib
# Load the trained model and scaler
model_rf = joblib.load("best_life_expectancy_model.pkl")  
scaler = joblib.load("scaler.pkl")

# Define app
st.image("Copilot_20260509_224803.png", width=700 )
st.write("Enter the following features to predict life expectancy:")

# ✅ Bind each input to a session_state key
st.number_input("Adult Mortality", min_value=0, max_value=1000, value=100, key="Adult Mortality")
st.number_input("Infant Deaths", min_value=0, max_value=1000, value=10, key="Infant Deaths") 
st.number_input("Alcohol", min_value=0.0, max_value=20.0, value=5.0, key="Alcohol")
st.number_input("Percentage Expenditure", min_value=0.0, max_value=100.0, value=5.0, key="Percentage Expenditure")
st.number_input("Hepatitis B", min_value=0, max_value=1000, value=100, key="Hepatitis B")
st.number_input("Measles", min_value=0, max_value=1000, value=10, key="Measles")
st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0, key="BMI")
st.number_input("Under-five Deaths", min_value=0, max_value=1000, value=10, key="Under-five Deaths")
st.number_input("Polio", min_value=0, max_value=1000, value=100, key="Polio")
st.number_input("Total Expenditure", min_value=0.0, max_value=100.0, value=5.0, key="Total Expenditure")
st.number_input("Diphtheria", min_value=0, max_value=1000, value=100, key="Diphtheria")
st.number_input("HIV/AIDS", min_value=0.0, max_value=100.0, value=0.1, key="HIV/AIDS")
st.number_input("GDP", min_value=0.0, max_value=100000.0, value=10000.0, key="GDP")
st.number_input("Population", min_value=0.0, max_value=100000000.0, value=1000000.0, key="Population")
st.number_input("Thinness 1-19 years", min_value=0.0, max_value=100.0, value=5.0, key="Thinness 1-19 years")
st.number_input("Thinness 5-9 years", min_value=0.0, max_value=100.0, value=5.0, key="Thinness 5-9 years")
st.number_input("Income Composition of Resources", min_value=0.0, max_value=1.0, value=0.5, key="Income Composition of Resources")
st.number_input("Schooling", min_value=0.0, max_value=20.0, value=10.0, key="Schooling") 

# ✅ Prediction button
if st.button("Predict Life Expectancy"):
    # Collect input features into a numpy array
    input_features = np.array([[st.session_state["Adult Mortality"],
                                st.session_state["Infant Deaths"],
                                st.session_state["Alcohol"],
                                st.session_state["Percentage Expenditure"],
                                st.session_state["Hepatitis B"],
                                st.session_state["Measles"],
                                st.session_state["BMI"],
                                st.session_state["Under-five Deaths"],
                                st.session_state["Polio"],
                                st.session_state["Total Expenditure"],
                                st.session_state["Diphtheria"],
                                st.session_state["HIV/AIDS"],
                                st.session_state["GDP"],
                                st.session_state["Population"],
                                st.session_state["Thinness 1-19 years"],
                                st.session_state["Thinness 5-9 years"],
                                st.session_state["Income Composition of Resources"],
                                st.session_state["Schooling"]]])
    
    # Scale the input features
    input_scaled = scaler.transform(input_features)
    
    # Predict life expectancy using the loaded model
    predicted_life_expectancy = model_rf.predict(input_scaled)
    
    # Display the prediction
    st.write(f"Predicted Life Expectancy: {predicted_life_expectancy[0]:.2f} years")
