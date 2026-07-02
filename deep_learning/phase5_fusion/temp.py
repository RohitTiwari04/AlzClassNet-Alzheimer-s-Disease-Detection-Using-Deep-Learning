import torch

state = torch.load(
    "C:/Users/HP/Desktop/AlzClassNet/deep_learning/phase3_mri/cnn_mri_4class_baseline.pth",
    map_location="cpu"
)

print(state.keys())
