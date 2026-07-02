import torch
import matplotlib.pyplot as plt

metrics = torch.load("fusion_training_metrics.pth")

epochs = range(1, len(metrics["train_loss"]) + 1)

# -------- LOSS CURVE --------
plt.figure()
plt.plot(epochs, metrics["train_loss"], label="Train Loss")
plt.plot(epochs, metrics["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Fusion Model Loss Curve")
plt.legend()
plt.grid(True)
plt.savefig("fusion_loss_curve.png", dpi=300)
plt.show()

# -------- ACCURACY CURVE --------
plt.figure()
plt.plot(epochs, metrics["train_acc"], label="Train Accuracy")
plt.plot(epochs, metrics["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Fusion Model Accuracy Curve")
plt.legend()
plt.grid(True)
plt.savefig("fusion_accuracy_curve.png", dpi=300)
plt.show()
