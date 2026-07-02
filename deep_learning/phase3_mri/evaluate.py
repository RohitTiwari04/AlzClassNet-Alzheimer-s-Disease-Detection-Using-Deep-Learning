import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import MRIDataset
from model import CNNBaseline

# -----------------------------
# CONFIG
# -----------------------------
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import Config

DATASET_PATH = Config.get_dataset_path()
MODEL_PATH = "cnn_mri_4class_baseline.pth"
BATCH_SIZE = 32

CLASS_NAMES = [
    "Non Demented",
    "Very Mild Dementia",
    "Mild Dementia",
    "Moderate Dementia"
]

# -----------------------------
# DEVICE
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# -----------------------------
# LOAD DATA (FULL DATASET)
# -----------------------------
dataset = MRIDataset(DATASET_PATH)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = CNNBaseline().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# -----------------------------
# PREDICTIONS
# -----------------------------
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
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
plt.title("Confusion Matrix — CNN MRI 4-Class")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# -----------------------------
# CLASSIFICATION REPORT
# -----------------------------
report = classification_report(
    all_labels,
    all_preds,
    target_names=CLASS_NAMES,
    digits=4
)

print("\nClassification Report:\n")
print(report)

with open("classification_report.txt", "w") as f:
    f.write(report)

print("Evaluation complete.")
print("Saved: confusion_matrix.png, classification_report.txt")
