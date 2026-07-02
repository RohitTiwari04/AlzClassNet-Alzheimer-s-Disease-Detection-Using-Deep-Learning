import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import tkinter as tk
from tkinter import filedialog

from fusion_model import FusionModel

# =========================
# PATH CONFIG
# =========================
CNN_WEIGHTS = "cnn_mri_4class_baseline.pth"
VIT_WEIGHTS = "vit_mri_4class_baseline.pth"
FUSION_WEIGHTS = "fusion_model.pth"
IMG_SIZE = 224

CLASS_NAMES = [
    "Non Demented",
    "Very Mild Dementia",
    "Mild Dementia",
    "Moderate Dementia"
]

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =========================
# FILE PICKER
# =========================
root = tk.Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select MRI Image",
    filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
)

if not image_path:
    raise ValueError("No image selected.")

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# LOAD MODEL
# =========================
model = FusionModel(CNN_WEIGHTS, VIT_WEIGHTS)
model.load_state_dict(torch.load(FUSION_WEIGHTS, map_location=device))
model.to(device)
model.eval()

# =========================
# LOAD IMAGE
# =========================
image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# =========================
# INFERENCE
# =========================
with torch.no_grad():
    outputs = model(image)
    probs = F.softmax(outputs, dim=1)
    conf, pred = torch.max(probs, dim=1)

# =========================
# OUTPUT
# =========================
print("\n===== Prediction Result =====")
print(f"Image           : {os.path.basename(image_path)}")
print(f"Predicted Class : {CLASS_NAMES[pred.item()]}")
print(f"Confidence      : {conf.item() * 100:.2f}%")
print("=============================")
