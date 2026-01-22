import streamlit as st
from PIL import Image
import numpy as np
import joblib
import os
import json
import base64
import requests
from io import BytesIO
from streamlit_cropper import st_cropper
from prepare_features import prepare_features_from_rgb
import warnings

# Filter one warning from program (the image is always converted to RGB not RGBA)
warnings.filterwarnings("ignore", "Palette images with Transparency expressed in bytes")

# Config app
st.set_page_config(page_title="🎨 Color Classifier", layout="centered")

# Load model/encoder
MODEL = joblib.load("color_classifier_best.pkl")
LE = joblib.load("label_encoder.pkl")

# Set json log and backend URL
LOG_JSON = "predictions_log.json"
BACKEND_URL = "http://127.0.0.1:5000/store"

st.title("🎨 Color Classifier")

# Initialize session states
# steps: 1 = no upload, 2 = cropping, 3 = predict, 4 = post-predict
if "step" not in st.session_state:
    st.session_state["step"] = 1
if "original_image" not in st.session_state:
    st.session_state["original_image"] = None
if "cropped_image" not in st.session_state:
    st.session_state["cropped_image"] = None
if "uploaded_filename" not in st.session_state:
    st.session_state["uploaded_filename"] = None
if "last_log_entry" not in st.session_state:
    st.session_state["last_log_entry"] = None

# File upload
if st.session_state["original_image"] is None:
    uploaded_file = st.file_uploader("📸 Choose an image to upload", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        st.session_state["original_image"] = Image.open(uploaded_file).convert("RGB")
        st.session_state["uploaded_filename"] = uploaded_file.name
        st.session_state["step"] = 2
        st.rerun()

# Image cropping
if st.session_state["step"] == 2:
    st.subheader("✂️ Crop Your Image")
    cropped_temp = st_cropper(
        st.session_state["original_image"],
        realtime_update=True,
        box_color="#FF0000",
        aspect_ratio=None
    )
    st.write("Adjust the cropping tool. When satisfied, click Confirm Crop.")

    if st.button("✅ Confirm Crop"):
        st.session_state["cropped_image"] = cropped_temp.copy() if cropped_temp is not None else None
        st.session_state["step"] = 3
        st.rerun()

# Metadata / model prediction
elif st.session_state["step"] == 3:
    st.subheader("🎯 Predict")
    if st.session_state["cropped_image"] is None:
        st.error("No cropped image found. Please return to crop step.")
        if st.button("Go to Crop"):
            st.session_state["step"] = 2
            st.rerun()
    else:
        st.image(st.session_state["cropped_image"], caption="Cropped Image", width='stretch')
        st.divider()
        st.subheader("📝 Add Metadata")
        name = st.text_input("Name")
        material = st.text_input("Material")
        item = st.text_input("Item")
        predict_btn = st.button("🎯 Predict")

        if predict_btn:
            if not all([name.strip(), material.strip(), item.strip()]):
                st.error("❌ Please fill in all metadata fields before predicting.")
            else:
                # Extract mean RGB and features
                cropped_np = np.array(st.session_state["cropped_image"])
                r_mean = int(cropped_np[:, :, 0].mean())
                g_mean = int(cropped_np[:, :, 1].mean())
                b_mean = int(cropped_np[:, :, 2].mean())
                features = prepare_features_from_rgb(r_mean, g_mean, b_mean)

                # Predictions
                pred = LE.inverse_transform([MODEL.predict([features])[0]])[0]

                # Encode cropped image
                buffered = BytesIO()
                st.session_state["cropped_image"].save(buffered, format="PNG")
                cropped_base64 = base64.b64encode(buffered.getvalue()).decode()

                # formatted for json
                log_entry = {
                    "filename": st.session_state["uploaded_filename"] or "",
                    "name": name,
                    "material": material,
                    "item": item,
                    "model_prediction": pred,
                    "cropped_image_base64": cropped_base64
                }
                data = []
                # Save locally to predictions_log.json
                if os.path.exists(LOG_JSON) and os.path.getsize(LOG_JSON) > 0:
                    with open(LOG_JSON, "r") as f:
                        try:
                            data = json.load(f)
                        except json.JSONDecodeError:
                            data = []
                #else:
                #    data = []
                data.append(log_entry)
                with open(LOG_JSON, "w") as f:
                    json.dump(data, f, indent=4)

                # Send to backend
                try:
                    response = requests.post(BACKEND_URL, json=log_entry, timeout=5)
                except Exception as e:
                    st.warning(f"⚠️ Could not reach backend: {e}")

                # Store last log entry in session and move to Step 4
                st.session_state["last_log_entry"] = log_entry
                st.session_state["step"] = 4
                st.rerun()

# Step 4 - prediction display and option to view backend and/or upload another image
elif st.session_state["step"] == 4 and st.session_state["last_log_entry"] is not None:
    st.subheader("✅ Prediction Complete")
    entry = st.session_state["last_log_entry"]

    # Display cropped image
    cropped_img_data = base64.b64decode(entry["cropped_image_base64"])
    cropped_img = Image.open(BytesIO(cropped_img_data))
    st.image(cropped_img, caption="Cropped Image", width='stretch')

    # Display predictions and metadata
    st.write(f"Name: {entry['name']}")
    st.write(f"Material: {entry['material']}")
    st.write(f"Item: {entry['item']}")
    st.success(f"🎯 Model Prediction: {entry['model_prediction']}")

    # Database link
    st.info(f"📄 Logged prediction and uploaded to [database](http://127.0.0.1:8000/table).")

    # Upload another image
    if st.button("📤 Upload Another Image"):
        st.session_state["step"] = 1
        st.session_state["original_image"] = None
        st.session_state["cropped_image"] = None
        st.session_state["uploaded_filename"] = None
        st.session_state["last_log_entry"] = None
        st.rerun()
