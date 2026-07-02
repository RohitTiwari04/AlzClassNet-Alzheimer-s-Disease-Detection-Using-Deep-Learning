import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class ViTModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        weights = ViT_B_16_Weights.DEFAULT
        self.vit = vit_b_16(weights=weights)

        # Replace classification head
        in_features = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.vit(x)
