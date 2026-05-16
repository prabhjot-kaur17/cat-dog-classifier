from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import streamlit as st

model = load_model("cat_dog_model.h5")

st.title("Cat vs Dog Classifier")

uploaded_file = st.file_uploader("Upload image")

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image)

    img = image.resize((100, 100))  # model input size
    img = np.array(img) / 255.0
    img = img.reshape(1, 100, 100, 3)

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        st.success("Dog 🐶")
    else:
        st.success("Cat 🐱")