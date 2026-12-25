import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# Initialize prediction history
if "history" not in st.session_state:
    st.session_state.history = []

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Digit Recognition")
st.write("Upload a handwritten digit image from 0 to 9.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/handwritten_digit_model.keras"
    )

try:
    model = load_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload your digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.subheader("Uploaded Image")
    st.image(image, width=200)

    if st.button("Recognize Digit"):

        # Prepare image
        processed_image = ImageOps.invert(image)
        processed_image = processed_image.resize((28, 28))

        image_array = np.array(
            processed_image
        ).astype("float32") / 255.0

        image_array = image_array.reshape(1, 28, 28, 1)

        # Predict digit
        prediction = model.predict(image_array, verbose=0)

        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100

        # Save prediction in history
        st.session_state.history.append({
            "Digit": digit,
            "Confidence": f"{confidence:.2f}%"
        })
        # Display result
        st.success(f"Predicted Digit: {digit}")
        st.write(f"Confidence: {confidence:.2f}%")

        # Display probabilities
        st.subheader("Prediction Probabilities")

        probabilities = prediction[0] * 100

        for i, probability in enumerate(probabilities):
            st.write(f"Digit {i}: {probability:.2f}%")
            # Prediction History
st.divider()

st.subheader("📜 Prediction History")

if st.session_state.history:
    st.table(st.session_state.history)
else:
    st.info("No predictions yet. Upload an image and recognize a digit.")

# Clear History Button
if st.button("Clear History"):
    st.session_state.history = []
    st.rerun()
