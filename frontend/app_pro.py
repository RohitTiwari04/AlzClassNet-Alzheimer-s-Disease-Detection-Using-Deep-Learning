import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import sys
import os
import cv2
import numpy as np

# --------------------------------
# PATH FIX
# --------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from deep_learning.phase5_fusion.fusion_model import FusionModel
from deep_learning.phase5_fusion.gradcam import GradCAM

# --------------------------------
# CONFIG
# --------------------------------
st.set_page_config(page_title="AlzClassNet Pro", layout="wide")

# --------------------------------
# CSS
# --------------------------------
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#0f172a,#1e293b); color:white;}
.main .block-container {max-width:1000px; margin:auto;}
.glass {background:rgba(255,255,255,0.08); padding:20px; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------
page = st.sidebar.radio("Navigation", ["Home","Predict","About"])

# --------------------------------
# CONSTANTS
# --------------------------------
IMG_SIZE = 224
CLASS_NAMES = ["Non Demented","Very Mild Dementia","Mild Dementia","Moderate Dementia"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------
# MODEL
# --------------------------------
@st.cache_resource
def load_model():
    model = FusionModel(
        "../deep_learning/phase5_fusion/cnn_mri_4class_baseline.pth",
        "../deep_learning/phase5_fusion/vit_mri_4class_baseline.pth"
    )

    checkpoint = torch.load(
        "../deep_learning/phase5_fusion/fusion_model.pth",
        map_location=device
    )

    # 🔥 Handle ALL formats
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model
model = load_model()

# GradCAM
target_layer = model.cnn.cnn.features[-1]
gradcam = GradCAM(model, target_layer)

# --------------------------------
# TRANSFORM
# --------------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# --------------------------------
# HOME
# --------------------------------
if page=="Home":
    st.title("🧠 Alzheimer Detection System")
    st.markdown('<div class="glass">CNN–ViT Fusion with Explainable AI</div>',unsafe_allow_html=True)

# --------------------------------
# PREDICT
# --------------------------------
elif page=="Predict":

    st.title("Upload MRI")

    # Controls
    use_gradcam = st.toggle("Enable Grad-CAM", True)
    opacity = st.slider("Heatmap Intensity",0.1,1.0,0.4)

    file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

    if file:
        image = Image.open(file).convert("RGB")
        img_resized = image.resize((224,224))
        st.image(image)

        if st.button("Analyze"):

            img_tensor = transform(image).unsqueeze(0).to(device)

            # NO torch.no_grad here
            outputs = model(img_tensor)
            probs = F.softmax(outputs,dim=1)[0]

            pred = torch.argmax(probs).item()
            conf = probs[pred].item()*100

            st.success("Done")
            st.metric("Prediction", CLASS_NAMES[pred])
            st.metric("Confidence", f"{conf:.2f}%")

            if use_gradcam:

                cam = gradcam.generate(img_tensor,pred, smooth=True)

                img_np = np.array(img_resized)

                heatmap = cv2.applyColorMap(
                    np.uint8(255*cam),
                    cv2.COLORMAP_JET
                )

                overlay = cv2.addWeighted(
                    img_np,
                    1-opacity,
                    heatmap,
                    opacity,
                    0
                )

                col1,col2 = st.columns(2)

                with col1:
                    st.image(img_np, caption="Original")

                with col2:
                    st.image(overlay, caption="Grad-CAM")

                # Download
                _,buffer = cv2.imencode(".png",overlay)

                st.download_button(
                    "Download Heatmap",
                    buffer.tobytes(),
                    "gradcam.png",
                    "image/png"
                )

# --------------------------------
# ABOUT
# --------------------------------
else:
    st.markdown('<div class="glass">Explainable Alzheimer Detection using Deep Learning</div>',unsafe_allow_html=True)