# library yang digunakan
import streamlit as st
import pandas as pd
import pickle
from PIL import Image
import numpy as np
import time

# import model iris
with open("model/generate_iris.pkl", 'rb') as file:  
    loaded_model_iris = pickle.load(file)

# import model heart_disease
with open("model/generate_heart_disease.pkl", 'rb') as file:  
    loaded_model_heart = pickle.load(file)

# set page config
st.set_page_config(page_title="Halaman Modelling", layout="wide", initial_sidebar_state="auto")

## Judul Halaman
def judul():
    st.write("""
    # Welcome to my machine learning dashboard
    This dashboard created by : [@akmal]
    """)
    st.html("<font face='Times New Roman'>This <b>is</b> a simple text in Times New Roman font.</font>")

add_selectitem = st.sidebar.selectbox("Want to open about?", ("Iris species!", "Heart Disease!", "About Me!"))

def iris():
    # Intro
    st.sidebar.write("Enter the features of the iris flower below:")
    st.header("*Iris Species Prediction*")
    st.image("image/iris.jpg", caption="Iris Flower")
    st.write("""
    This app predicts the **Iris Species**
    Data obtained from the [iris dataset](https://www.kaggle.com/uciml/iris) by UCIML. 
    """)
    
    # Input features
    sepal_length = st.sidebar.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.0)
    sepal_width = st.sidebar.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5, key="sepal_width")
    petal_length = st.sidebar.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.5, key="petal_length")
    petal_width = st.sidebar.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2, key="petal_width")
    data = {
        'sepal_length': sepal_length,
        'sepal_width': sepal_width,
        'petal_length': petal_length,
        'petal_width': petal_width
    }
    # Create DataFrame for prediction
    features = pd.DataFrame(data, index=[0])
    if st.sidebar.button("Predict"):
        
        # Make prediction
        prediction = loaded_model_iris.predict(features)
        result = ['Iris-setosa' if prediction == 0 else 'Iris-versicolor' if prediction == 1 else 'Iris-virginica']
        output = str(result[0])
        with st.spinner("Predicting..."):
            time.sleep(2)
            st.balloons()
            st.success(f"The predicted species is: {output}")

def heart():
    # Intro
    st.sidebar.write("Enter the features of the patient below:")
    st.header("*Heart Disease Prediction*")
    st.image("image/heart-disease.jpg", caption="Heart Disease")
    st.write("""
    This app predicts the **Heart Disease**
    Data obtained from the [heart disease dataset](https://www.kaggle.com/ronitf/heart-disease-uci) by Ronitf. 
    """)
    
    # Input features
    age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=50)
    sex_labels = {0: "Perempuan", 1: "Laki-laki"}
    sex = st.sidebar.selectbox(
        "Jenis kelamin",
        options=list(sex_labels),
        format_func=sex_labels.__getitem__,
    )
    cp_labels = {
        1: "Angina tipikal",
        2: "Angina atipikal",
        3: "Nyeri non-angina",
        4: "Asimtomatik",
    }
    cp = st.sidebar.selectbox(
        "Jenis nyeri dada",
        options=list(cp_labels),
        format_func=cp_labels.__getitem__,
    )
    thalach = st.sidebar.number_input("Maximum Heart Rate Achieved (thalach)", min_value=60, max_value=220, value=150)
    exang_labels = {0: "Tidak", 1: "Ya"}
    exang = st.sidebar.selectbox(
        "Angina saat aktivitas fisik",
        options=list(exang_labels),
        format_func=exang_labels.__getitem__,
    )
    oldpeak = st.sidebar.number_input("ST Depression Induced by Exercise Relative to Rest (oldpeak)", min_value=0.0, max_value=10.0, value=1.0)
    slope_labels = {
        0: "Kategori 0",
        1: "Kategori 1",
        2: "Kategori 2",
    }
    slope = st.sidebar.selectbox(
        "Kemiringan segmen ST",
        options=list(slope_labels),
        format_func=slope_labels.__getitem__,
    )
    ca = st.sidebar.selectbox("Number of Major Vessels Colored by Fluoroscopy (ca)", options=[0, 1, 2, 3])
    thal_labels = {
        1: "Normal",
        2: "Defek tetap",
        3: "Defek reversibel",
    }
    thal = st.sidebar.selectbox(
        "Hasil pemindaian talium",
        options=list(thal_labels),
        format_func=thal_labels.__getitem__,
    )
    
    data = {
        "cp": cp,
        "thalach": thalach,
        "slope": slope,
        "oldpeak": oldpeak,
        "exang": exang,
        "ca": ca,
        "thal": thal,
        "sex": sex,
        "age": age,
    }

    return pd.DataFrame([data])
    
def about_me():
    st.write("""
    This app is created by **Akmal**
    """)
if add_selectitem == "Iris species!":
    iris()
if add_selectitem == "Heart Disease!":
    features = heart()

    if st.sidebar.button("Predict"):
        with st.spinner("Predicting..."):
            prediction = loaded_model_heart.predict(features)[0]

        if prediction == 0:
            st.balloons()
            st.success("Model prediction: No Heart Disease")
        else:
            st.warning("Model prediction: Heart Disease")
if add_selectitem == "About Me!":
    judul()
    about_me()
