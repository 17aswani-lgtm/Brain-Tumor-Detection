
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Brain Tumor Detection System")
st.caption("AI-Based MRI Image Classification")

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model("brain_tumor_model.keras")
    mobile = tf.keras.models.load_model("mobilenetv2_brain_tumor.keras")
    return cnn, mobile

cnn_model, mobile_model = load_models()

classes = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

col1, col2 = st.columns(2)

with col1:
    st.metric("Custom CNN Accuracy", "86.91%")

with col2:
    st.metric("MobileNetV2 Accuracy", "78.62%")

st.divider()

uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

model_choice = st.selectbox(
    "Select AI Model",
    ["Custom CNN", "MobileNetV2", "Compare Both Models"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded MRI Image", width=350)

    if st.button("Analyze MRI Image", type="primary"):

        with st.spinner("AI model is analyzing the image..."):

            if model_choice == "Custom CNN":
                resized = image.resize((224, 224))
                array = np.array(resized, dtype=np.float32)
                array = np.expand_dims(array, axis=0)

                predictions = cnn_model.predict(array, verbose=0)[0]

                index = np.argmax(predictions)

                st.success(f"Prediction: {classes[index]}")
                st.write(f"Confidence: {predictions[index] * 100:.2f}%")

                st.bar_chart({
                    classes[i]: float(predictions[i] * 100)
                    for i in range(4)
                })

            elif model_choice == "MobileNetV2":
                resized = image.resize((160, 160))
                array = np.array(resized, dtype=np.float32)
                array = np.expand_dims(array, axis=0)
                array = preprocess_input(array)

                predictions = mobile_model.predict(array, verbose=0)[0]

                index = np.argmax(predictions)

                st.success(f"Prediction: {classes[index]}")
                st.write(f"Confidence: {predictions[index] * 100:.2f}%")

                st.bar_chart({
                    classes[i]: float(predictions[i] * 100)
                    for i in range(4)
                })

            else:
                resized_cnn = image.resize((224, 224))
                array_cnn = np.array(resized_cnn, dtype=np.float32)
                array_cnn = np.expand_dims(array_cnn, axis=0)

                resized_mobile = image.resize((160, 160))
                array_mobile = np.array(resized_mobile, dtype=np.float32)
                array_mobile = np.expand_dims(array_mobile, axis=0)
                array_mobile = preprocess_input(array_mobile)

                cnn_result = cnn_model.predict(array_cnn, verbose=0)[0]
                mobile_result = mobile_model.predict(array_mobile, verbose=0)[0]

                results = [
                    ("Custom CNN", cnn_result),
                    ("MobileNetV2", mobile_result)
                ]

                for name, result in results:
                    index = np.argmax(result)

                    st.subheader(name)
                    st.success(f"Prediction: {classes[index]}")
                    st.write(f"Confidence: {result[index] * 100:.2f}%")

                    st.bar_chart({
                        classes[i]: float(result[i] * 100)
                        for i in range(4)
                    })

st.divider()
st.caption(
    "Academic project demonstration only. "
    "This application is not a medical diagnostic tool."
)
