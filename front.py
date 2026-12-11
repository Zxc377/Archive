import streamlit as st
import requests


st.title("Front")

st.text("Download Images")

st.text("Download Images here and model can be predict")
api_url = "http://127.0.0.1:8000/predict/"

uploaded_file = st.file_uploader("Upload Image",accept_multiple_files=False, type=["png", "jpg", "jpeg"])

if uploaded_file:
    for file in uploaded_file:
        st.image(file)

if st.button("Predict"):
    for file in uploaded_file:

        files = {"image":file.getvalue()}
        response = requests.post(api_url, files={"image":file})

        if response.status_code == 200:
            result = response.json()
            st.succes(f"Model think this is a:{result['Answer']}")

        else:
            st.error("API Error")