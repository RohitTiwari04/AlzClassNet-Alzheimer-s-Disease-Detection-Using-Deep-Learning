import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import MRIDataset
from fusion_model import FusionModel

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import Config

DATASET_PATH = Config.get_dataset_path()
CNN_WEIGHTS = r"..\phase3_mri\cnn_mri_4class_baseline.pth"
VIT_WEIGHTS = r"..\phase4_vit\vit_mri_4class_baseline.pth"
FUSION_WEIGHTS = "fusion_model.pth"

BATCH_SIZE = 16

CLASS_NAMES = [
    "Non Demented",
    "Very Mild Dementia",
    "Mild Dementia",
    "Moderate Dementia"
]

# --------------------------------------------------
# DEVICE
# --------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------
dataset = MRIDataset(DATASET_PATH)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
model = FusionModel(CNN_WEIGHTS, VIT_WEIGHTS).to(device)
model.load_state_dict(torch.load(FUSION_WEIGHTS, map_location=device))
model.eval()

# --------------------------------------------------
# INFERENCE
# --------------------------------------------------
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix — CNN + ViT Fusion")
plt.tight_layout()
plt.savefig("fusion_confusion_matrix.png")
plt.show()

# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------
report = classification_report(
    all_labels,
    all_preds,
    target_names=CLASS_NAMES,
    digits=4
)

print("\nClassification Report (Fusion Model):\n")
print(report)

with open("fusion_classification_report.txt", "w") as f:
    f.write(report)

# --------------------------------------------------
# CLASS-WISE F1 SCORE BAR GRAPH
# --------------------------------------------------
report_dict = classification_report(
    all_labels,
    all_preds,
    target_names=CLASS_NAMES,
    output_dict=True
)

f1_scores = [report_dict[c]["f1-score"] for c in CLASS_NAMES]

plt.figure(figsize=(7, 5))
plt.bar(CLASS_NAMES, f1_scores)
plt.ylim(0, 1.05)
plt.ylabel("F1-score")
plt.title("Class-wise F1 Score — CNN + ViT Fusion")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("fusion_f1_score_bar.png")
plt.show()

print("Fusion evaluation complete. All files saved.")
