import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np

# ✅ Set page configuration
st.set_page_config(page_title="Smart Waste Classifier", layout="centered")

# ✅ Constants
IMAGE_SIZE = 128
CLASS_NAMES = ['Plastic', 'Organic', 'Recyclable', 'Hazardous']  # Update these if your folders are different

# ✅ Load model (cached for efficiency)
@st.cache_resource
def load_model_cached():
    return load_model("waste_classifier_model.h5")  # Ensure this file is in the same directory

model = load_model_cached()

# ✅ UI Header
st.title("♻ Smart Waste Classifier")
st.markdown("""
Upload a waste image to classify it into one of the following categories:
- *Plastic*
- *Organic*
- *Recyclable*
- *Hazardous*
""")

# ✅ Image Upload
uploaded_file = st.file_uploader("📁 Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="📸 Uploaded Image", use_container_width=True)

    # ✅ Image preprocessing
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ✅ Prediction
    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_class = CLASS_NAMES[predicted_index]

    # ✅ Output
    st.subheader("🧠 Prediction:")
    st.success(f"This waste is classified as *{predicted_class}*.")

    st.markdown("### 📊 Confidence Scores:")
    for i, cls in enumerate(CLASS_NAMES):
        st.write(f"- {cls}: *{prediction[0][i]*100:.2f}%*")