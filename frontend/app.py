# import sys
# import os

# # Add project root to path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# import streamlit as st
# import torch
# import torch.nn.functional as F
# from torchvision import transforms
# from PIL import Image
# import sys
# import os

# # --------------------------------
# # Add fusion model path
# # --------------------------------
# # sys.path.append("../deep_learning/phase5_fusion")

# from deep_learning.phase5_fusion.fusion_model import FusionModel

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms   # ✅ THIS LINE

import sys
import os

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from deep_learning.phase5_fusion.fusion_model import FusionModel

# --------------------------------
# Page config
# --------------------------------
st.set_page_config(
    page_title="AlzClassNet - Alzheimer Detection",
    layout="centered"
)

# --------------------------------
# Constants
# --------------------------------
IMG_SIZE = 224
CLASS_NAMES = [
    "Non Demented",
    "Very Mild Dementia",
    "Mild Dementia",
    "Moderate Dementia"
]

CNN_WEIGHTS = "../deep_learning/phase5_fusion/cnn_mri_4class_baseline.pth"
VIT_WEIGHTS = "../deep_learning/phase5_fusion/vit_mri_4class_baseline.pth"
FUSION_WEIGHTS = "../deep_learning/phase5_fusion/fusion_model.pth"

# --------------------------------
# Device
# --------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------
# Load model (cached)
# --------------------------------
@st.cache_resource
def load_model():
    model = FusionModel(CNN_WEIGHTS, VIT_WEIGHTS)
    model.load_state_dict(torch.load(FUSION_WEIGHTS, map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

# --------------------------------
# Image transform
# --------------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------
# UI
# --------------------------------
st.title("🧠 AlzClassNet")
st.subheader("CNN–ViT Fusion Model for Alzheimer’s Detection")

st.markdown(
    """
    Upload a **brain MRI image** to predict the stage of Alzheimer’s disease.
    """
)

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Image", use_column_width=True)

    if st.button("🔍 Predict"):
        with st.spinner("Analyzing MRI image..."):
            img_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(img_tensor)
                probs = F.softmax(outputs, dim=1)
                confidence, pred = torch.max(probs, dim=1)

            st.success("Prediction Completed ✅")

            st.markdown("### 🧾 Prediction Result")
            st.write(f"**Predicted Class:** {CLASS_NAMES[pred.item()]}")
            st.write(f"**Confidence:** {confidence.item() * 100:.2f}%")

else:
    st.info("Please upload an MRI image to begin.")