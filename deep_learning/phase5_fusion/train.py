import torch
from torch.utils.data import DataLoader, random_split
import sys
from pathlib import Path

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import Config

from dataset import MRIDataset
from fusion_model import FusionModel

# Load configuration from environment
DATASET_PATH = Config.get_dataset_path()
CNN_WEIGHTS = r"..\phase3_mri\cnn_mri_4class_baseline.pth"
VIT_WEIGHTS = r"..\phase4_vit\vit_mri_4class_baseline.pth"

BATCH_SIZE = Config.get_batch_size()
EPOCHS = Config.get_epochs()
LR = Config.get_learning_rate()

# ---------------- DEVICE ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ---------------- DATA ----------------
dataset = MRIDataset(DATASET_PATH)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- MODEL ----------------
model = FusionModel(CNN_WEIGHTS, VIT_WEIGHTS).to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

# ---------------- METRICS ----------------
train_loss, val_loss = [], []
train_acc, val_acc = [], []

# ---------------- TRAIN ----------------
for epoch in range(EPOCHS):
    model.train()
    correct = total = running_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)

    train_loss.append(running_loss / len(train_loader))
    train_acc.append(100 * correct / total)

    model.eval()
    correct = total = running_loss = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            running_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

    val_loss.append(running_loss / len(val_loader))
    val_acc.append(100 * correct / total)

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Acc: {train_acc[-1]:.2f}% | "
        f"Val Acc: {val_acc[-1]:.2f}%"
    )

# ---------------- SAVE ----------------
torch.save({
    "train_loss": train_loss,
    "val_loss": val_loss,
    "train_acc": train_acc,
    "val_acc": val_acc
}, "fusion_training_metrics.pth")

print("Metrics saved for plotting.")
